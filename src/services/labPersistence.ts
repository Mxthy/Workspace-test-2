import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';

import {
  verifyRunBundleSchema,
  type BundleVerificationResult,
  type RunBundleArtifact,
} from '../experiments/runBundle.ts';
import {
  NOMINAL_DOMAIN_CONFIG,
  OOD_DOMAIN_CONFIG,
} from '../physics/environmentInterface.ts';
import {DOF_COUNT, VIVI_ANTHROPOMETRY} from '../sim/viviContract.ts';
import type {
  BodyConfigRecord,
  RunDetailResponse,
  RunJobRecord,
  WorldConfigRecord,
} from './labTypes.ts';

function sha256(content: string | Buffer): string {
  return crypto.createHash('sha256').update(content).digest('hex');
}

function sanitizeId(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 80);
}

export class LabPersistenceStore {
  readonly baseDir: string;
  readonly runsDir: string;
  readonly bodyConfigsDir: string;
  readonly worldConfigsDir: string;
  private readonly baselineRunSourceDir: string;

  constructor(
    baseDir = path.resolve('artifacts/lab_db'),
    baselineRunSourceDir = path.resolve('artifacts/runs/s0_latest'),
  ) {
    this.baseDir = path.resolve(baseDir);
    this.runsDir = path.join(this.baseDir, 'runs');
    this.bodyConfigsDir = path.join(this.baseDir, 'body_configs');
    this.worldConfigsDir = path.join(this.baseDir, 'world_configs');
    this.baselineRunSourceDir = path.resolve(baselineRunSourceDir);
  }

  async init(): Promise<void> {
    await fs.mkdir(this.runsDir, {recursive: true});
    await fs.mkdir(this.bodyConfigsDir, {recursive: true});
    await fs.mkdir(this.worldConfigsDir, {recursive: true});

    await this.seedDefaultBodyConfigs();
    await this.seedDefaultWorldConfigs();
    await this.seedBaselineRunIfPresent();
    await this.recoverStaleRunningJobs();
  }

  private async seedDefaultBodyConfigs(): Promise<void> {
    const defaultPath = path.join(this.bodyConfigsDir, 'vivi_nominal_v2.json');
    try {
      await fs.access(defaultPath);
    } catch {
      const record: BodyConfigRecord = {
        id: 'vivi_nominal_v2',
        name: 'DCs_Vivi_n_v01 Nominal 12-DoF',
        version: '2.0.0',
        createdAtIso: new Date().toISOString(),
        dofCount: DOF_COUNT,
        upperArmLengthM: VIVI_ANTHROPOMETRY.upperArmLength,
        forearmLengthM: VIVI_ANTHROPOMETRY.forearmLength,
        shoulderHalfWidthM: VIVI_ANTHROPOMETRY.shoulderHalfWidth,
        massNotes: 'Arm lengths measured from VRM; link masses/inertias/damping are provisional parameters.',
        notes: 'Canonical 12-DoF coupled revolute upper-body contract (2 Neck + 5 L Arm + 5 R Arm).',
        lockedContract: true,
        originTag: 'measured_vrm_geometry',
      };
      await fs.writeFile(defaultPath, JSON.stringify(record, null, 2), 'utf8');
    }
  }

  private async seedDefaultWorldConfigs(): Promise<void> {
    const defaults: WorldConfigRecord[] = [
      {
        id: 'nominal_id',
        name: 'Nominal In-Distribution',
        version: '1.0.0',
        createdAtIso: new Date().toISOString(),
        isOod: false,
        domainConfig: {...NOMINAL_DOMAIN_CONFIG},
        notes: 'Default training & ID holdout physics parameters (g=-9.81, delay=1 step).',
      },
      {
        id: 'ood_heavy_weak_delayed',
        name: 'OOD Heavy / Weak / Delayed',
        version: '1.0.0',
        createdAtIso: new Date().toISOString(),
        isOod: true,
        domainConfig: {...OOD_DOMAIN_CONFIG},
        notes: 'OOD stress configuration (1.45x mass, 0.72x actuator, 2-step delay, 2x noise).',
      },
    ];
    for (const cfg of defaults) {
      const filePath = path.join(this.worldConfigsDir, `${cfg.id}.json`);
      try {
        await fs.access(filePath);
      } catch {
        await fs.writeFile(filePath, JSON.stringify(cfg, null, 2), 'utf8');
      }
    }
  }

  private async seedBaselineRunIfPresent(): Promise<void> {
    const entries = await fs.readdir(this.runsDir);
    if (entries.length > 0) return;

    const reportPath = path.join(this.baselineRunSourceDir, 'run_report.json');
    try {
      const raw = await fs.readFile(reportPath, 'utf8');
      const bundle = JSON.parse(raw) as RunBundleArtifact;
      const runDir = this.getRunDir(bundle.runId);
      await fs.mkdir(runDir, {recursive: true});
      await fs.writeFile(path.join(runDir, 'run_report.json'), raw, 'utf8');

      for (const extra of ['SHA256SUMS.json', 's0_policy_checkpoint.json', 's1_policy_checkpoint.json', 'world_model_checkpoint.json']) {
        try {
          const buf = await fs.readFile(path.join(this.baselineRunSourceDir, extra));
          await fs.writeFile(path.join(runDir, extra), buf);
        } catch {
          // Optional checkpoint/hash file in baseline dir
        }
      }

      const job = this.jobFromBundle(bundle, runDir, 'baseline_imported');
      await this.saveJob(job);
      await this.appendLog(
        bundle.runId,
        `[Persistence] Indexed existing repository RunBundle ${bundle.runId} from ${this.baselineRunSourceDir}`,
      );
    } catch {
      // No baseline run on disk yet; runs list starts cleanly empty
    }
  }

  private async recoverStaleRunningJobs(): Promise<void> {
    const entries = await fs.readdir(this.runsDir, {withFileTypes: true});
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const job = await this.readJob(entry.name);
      if (job && (job.status === 'running' || job.status === 'queued')) {
        job.status = 'interrupted_restart';
        job.updatedAtIso = new Date().toISOString();
        job.finishedAtIso = job.updatedAtIso;
        job.errorMessage = 'Server restarted while training job was active; marked interrupted.';
        await this.saveJob(job);
        await this.appendLog(job.runId, `[Persistence] ${job.errorMessage}`);
      }
    }
  }

  getRunDir(runId: string): string {
    return path.join(this.runsDir, sanitizeId(runId));
  }

  jobFromBundle(
    bundle: RunBundleArtifact,
    runDir: string,
    preset: RunJobRecord['preset'],
  ): RunJobRecord {
    const s0Gate = bundle.trainedS0?.curriculumGate?.stages?.S0 ?? null;
    const s1Stage = bundle.s1Coordinated?.trained?.curriculumGate?.status ?? null;
    const s1Gate: RunJobRecord['s1Gate'] = s1Stage
      ? s1Stage
      : s0Gate === 'FAIL'
        ? 'UNREACHABLE'
        : null;

    return {
      runId: bundle.runId,
      preset,
      status: 'completed',
      workerTarget: 'local_node_child',
      createdAtIso: bundle.timestampIso,
      updatedAtIso: bundle.timestampIso,
      finishedAtIso: bundle.timestampIso,
      policyInitSeed: bundle.seeds?.policyInitSeed ?? 1337,
      worldConfigId: bundle.domainConfigs?.nominal?.label ?? 'nominal_id',
      domainLabel: bundle.domainConfigs?.nominal?.label ?? 'nominal_id',
      s0Gate: s0Gate === 'PASS' || s0Gate === 'FAIL' ? s0Gate : 'UNKNOWN',
      s1Gate,
      holdoutS0SuccessRate: bundle.trainedS0?.holdoutReportId?.aggregateSuccessRate ?? null,
      holdoutS1SuccessRate:
        bundle.s1Coordinated?.trained?.holdoutReportId?.aggregateSuccessRate ?? null,
      worldModelGainPct: bundle.worldModel?.holdoutMetrics?.gainVsPersistencePct ?? null,
      worldModelOodValidated: bundle.worldModel?.suitability?.ood?.validated ?? null,
      errorMessage: null,
      artifactDir: runDir,
    };
  }

  async saveJob(job: RunJobRecord): Promise<void> {
    const runDir = this.getRunDir(job.runId);
    await fs.mkdir(runDir, {recursive: true});
    await fs.writeFile(path.join(runDir, 'job.json'), JSON.stringify(job, null, 2), 'utf8');
  }

  async readJob(runId: string): Promise<RunJobRecord | null> {
    const jobPath = path.join(this.getRunDir(runId), 'job.json');
    try {
      const raw = await fs.readFile(jobPath, 'utf8');
      return JSON.parse(raw) as RunJobRecord;
    } catch {
      return null;
    }
  }

  async appendLog(runId: string, line: string): Promise<void> {
    const runDir = this.getRunDir(runId);
    await fs.mkdir(runDir, {recursive: true});
    const stamped = line.endsWith('\n') ? line : `${line}\n`;
    await fs.appendFile(path.join(runDir, 'run.log'), stamped, 'utf8');
  }

  async readLogs(runId: string): Promise<string> {
    try {
      return await fs.readFile(path.join(this.getRunDir(runId), 'run.log'), 'utf8');
    } catch {
      return '';
    }
  }

  async listRuns(filters?: {
    status?: string;
    stage?: string;
    gate?: string;
  }): Promise<RunJobRecord[]> {
    const entries = await fs.readdir(this.runsDir, {withFileTypes: true});
    const jobs: RunJobRecord[] = [];
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const job = await this.readJob(entry.name);
      if (!job) continue;
      if (filters?.status && job.status !== filters.status) continue;
      if (filters?.stage === 'S1' && job.s1Gate === null) continue;
      if (filters?.gate && job.s0Gate !== filters.gate && job.s1Gate !== filters.gate) continue;
      jobs.push(job);
    }
    jobs.sort((a, b) => b.createdAtIso.localeCompare(a.createdAtIso));
    return jobs;
  }

  async listRunArtifacts(
    runId: string,
  ): Promise<Array<{name: string; sizeBytes: number; sha256: string}>> {
    const runDir = this.getRunDir(runId);
    try {
      const entries = await fs.readdir(runDir, {withFileTypes: true});
      const out: Array<{name: string; sizeBytes: number; sha256: string}> = [];
      for (const e of entries) {
        if (!e.isFile()) continue;
        const buf = await fs.readFile(path.join(runDir, e.name));
        out.push({
          name: e.name,
          sizeBytes: buf.byteLength,
          sha256: sha256(buf),
        });
      }
      return out.sort((a, b) => a.name.localeCompare(b.name));
    } catch {
      return [];
    }
  }

  async getRunDetail(runId: string): Promise<RunDetailResponse | null> {
    const job = await this.readJob(runId);
    if (!job) return null;
    const runDir = this.getRunDir(runId);

    let bundle: RunBundleArtifact | null = null;
    try {
      bundle = JSON.parse(
        await fs.readFile(path.join(runDir, 'run_report.json'), 'utf8'),
      ) as RunBundleArtifact;
    } catch {
      bundle = null;
    }

    let sha256Sums: Record<string, unknown> | null = null;
    try {
      sha256Sums = JSON.parse(
        await fs.readFile(path.join(runDir, 'SHA256SUMS.json'), 'utf8'),
      ) as Record<string, unknown>;
    } catch {
      sha256Sums = null;
    }

    const artifacts = await this.listRunArtifacts(runId);
    return {job, bundle, sha256Sums, artifacts};
  }

  async importRunBundle(bundle: RunBundleArtifact): Promise<{
    job: RunJobRecord;
    verification: BundleVerificationResult;
  }> {
    const verification = verifyRunBundleSchema(bundle);
    if (!verification.valid) {
      throw new Error(`Invalid RunBundle: ${verification.errors.join('; ')}`);
    }

    const safeId = sanitizeId(bundle.runId);
    const normalizedBundle: RunBundleArtifact = {...bundle, runId: safeId};
    const runDir = this.getRunDir(safeId);
    await fs.mkdir(runDir, {recursive: true});

    const reportText = JSON.stringify(normalizedBundle, null, 2);
    await fs.writeFile(path.join(runDir, 'run_report.json'), reportText, 'utf8');
    await fs.writeFile(
      path.join(runDir, 'SHA256SUMS.json'),
      JSON.stringify(
        {
          runId: safeId,
          importedAtIso: new Date().toISOString(),
          sha256: {'run_report.json': sha256(reportText)},
        },
        null,
        2,
      ),
      'utf8',
    );

    const job = this.jobFromBundle(normalizedBundle, runDir, 'bundle_imported');
    await this.saveJob(job);
    await this.appendLog(safeId, `[Import] Verified and persisted imported RunBundle ${safeId}`);
    return {job, verification};
  }

  async listBodyConfigs(): Promise<BodyConfigRecord[]> {
    const files = await fs.readdir(this.bodyConfigsDir);
    const records: BodyConfigRecord[] = [];
    for (const f of files) {
      if (!f.endsWith('.json')) continue;
      const parsed = JSON.parse(
        await fs.readFile(path.join(this.bodyConfigsDir, f), 'utf8'),
      ) as BodyConfigRecord;
      records.push(parsed);
    }
    return records.sort((a, b) => a.createdAtIso.localeCompare(b.createdAtIso));
  }

  async saveBodyConfig(input: Partial<BodyConfigRecord> & {name: string}): Promise<BodyConfigRecord> {
    const id = sanitizeId(input.id || `body_${Date.now()}`);
    const record: BodyConfigRecord = {
      id,
      name: input.name.trim() || id,
      version: input.version?.trim() || '2.1.0',
      createdAtIso: input.createdAtIso ?? new Date().toISOString(),
      dofCount: DOF_COUNT,
      upperArmLengthM: Number(input.upperArmLengthM ?? VIVI_ANTHROPOMETRY.upperArmLength),
      forearmLengthM: Number(input.forearmLengthM ?? VIVI_ANTHROPOMETRY.forearmLength),
      shoulderHalfWidthM: Number(input.shoulderHalfWidthM ?? VIVI_ANTHROPOMETRY.shoulderHalfWidth),
      massNotes: input.massNotes?.trim() || 'Provisional segment inertia assumptions',
      notes: input.notes?.trim() || '',
      lockedContract: true,
      originTag: input.originTag ?? 'user_configured',
    };
    await fs.writeFile(
      path.join(this.bodyConfigsDir, `${id}.json`),
      JSON.stringify(record, null, 2),
      'utf8',
    );
    return record;
  }

  async listWorldConfigs(): Promise<WorldConfigRecord[]> {
    const files = await fs.readdir(this.worldConfigsDir);
    const records: WorldConfigRecord[] = [];
    for (const f of files) {
      if (!f.endsWith('.json')) continue;
      const parsed = JSON.parse(
        await fs.readFile(path.join(this.worldConfigsDir, f), 'utf8'),
      ) as WorldConfigRecord;
      records.push(parsed);
    }
    return records.sort((a, b) => a.createdAtIso.localeCompare(b.createdAtIso));
  }

  async getWorldConfig(id: string): Promise<WorldConfigRecord | null> {
    try {
      const raw = await fs.readFile(
        path.join(this.worldConfigsDir, `${sanitizeId(id)}.json`),
        'utf8',
      );
      return JSON.parse(raw) as WorldConfigRecord;
    } catch {
      return null;
    }
  }

  async saveWorldConfig(
    input: Partial<WorldConfigRecord> & {name: string},
  ): Promise<WorldConfigRecord> {
    const id = sanitizeId(input.id || `world_${Date.now()}`);
    const base = input.isOod ? OOD_DOMAIN_CONFIG : NOMINAL_DOMAIN_CONFIG;
    const record: WorldConfigRecord = {
      id,
      name: input.name.trim() || id,
      version: input.version?.trim() || '1.0.0',
      createdAtIso: input.createdAtIso ?? new Date().toISOString(),
      isOod: Boolean(input.isOod),
      domainConfig: {
        ...base,
        ...(input.domainConfig ?? {}),
        label: input.domainConfig?.label?.trim() || id,
      },
      notes: input.notes?.trim() || '',
    };
    await fs.writeFile(
      path.join(this.worldConfigsDir, `${id}.json`),
      JSON.stringify(record, null, 2),
      'utf8',
    );
    return record;
  }
}
