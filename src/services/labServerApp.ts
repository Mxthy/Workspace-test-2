import {spawn, type ChildProcess} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import express, {type Express, type Request, type Response} from 'express';

import type {RunBundleArtifact} from '../experiments/runBundle.ts';
import {LabPersistenceStore} from './labPersistence.ts';
import type {
  RunJobRecord,
  StartRunRequest,
  WorkerProviderStatus,
} from './labTypes.ts';

export interface LabServerOptions {
  store?: LabPersistenceStore;
  externalWorkerUrl?: string;
  externalWorkerToken?: string;
  writePublicOnRun?: boolean;
}

export interface LabServerContext {
  app: Express;
  store: LabPersistenceStore;
  activeProcesses: Map<string, ChildProcess>;
  shutdown: () => Promise<void>;
}

function redactUrl(url: string | undefined): string | null {
  if (!url?.trim()) return null;
  try {
    const u = new URL(url.trim());
    return `${u.protocol}//${u.host}${u.pathname}`;
  } catch {
    return '[invalid-url]';
  }
}

export async function createLabServerApp(
  options: LabServerOptions = {},
): Promise<LabServerContext> {
  const store = options.store ?? new LabPersistenceStore();
  await store.init();

  const externalWorkerUrl = (
    options.externalWorkerUrl ?? process.env.EXTERNAL_WORKER_URL ?? ''
  ).trim();
  const externalWorkerToken = (
    options.externalWorkerToken ?? process.env.EXTERNAL_WORKER_TOKEN ?? ''
  ).trim();

  const activeProcesses = new Map<string, ChildProcess>();
  const app = express();
  app.use(express.json({limit: '25mb'}));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      ok: true,
      service: 'vivi-embodied-lab-server',
      activeRunningCount: activeProcesses.size,
      timestampIso: new Date().toISOString(),
    });
  });

  app.get('/api/worker/status', (_req: Request, res: Response) => {
    const status: WorkerProviderStatus = {
      localWorkerAvailable: true,
      externalWorkerConfigured: Boolean(externalWorkerUrl),
      externalWorkerUrlRedacted: redactUrl(externalWorkerUrl),
      activeRunningCount: activeProcesses.size,
      storageDir: store.baseDir,
      nodeVersion: process.version,
    };
    res.json(status);
  });

  app.get('/api/runs', async (req: Request, res: Response) => {
    try {
      const status = typeof req.query.status === 'string' ? req.query.status : undefined;
      const stage = typeof req.query.stage === 'string' ? req.query.stage : undefined;
      const gate = typeof req.query.gate === 'string' ? req.query.gate : undefined;
      const runs = await store.listRuns({status, stage, gate});
      res.json({runs});
    } catch (err) {
      res.status(500).json({error: err instanceof Error ? err.message : String(err)});
    }
  });

  app.post('/api/runs', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as StartRunRequest;
      const preset: 'quick' | 'full' = body.preset === 'full' ? 'full' : 'quick';
      const policyInitSeed = Number.isFinite(body.policyInitSeed)
        ? Math.round(Number(body.policyInitSeed))
        : 1337;
      const worldConfigId = (body.worldConfigId ?? 'nominal_id').trim() || 'nominal_id';
      const worldCfg = await store.getWorldConfig(worldConfigId);
      const requestedTarget = body.workerTarget ?? 'local_node_child';

      const runId = `vivi_lab_${preset}_${Date.now()}`;
      const runDir = store.getRunDir(runId);
      await fs.mkdir(runDir, {recursive: true});

      const nowIso = new Date().toISOString();
      const job: RunJobRecord = {
        runId,
        preset,
        status: 'running',
        workerTarget:
          requestedTarget === 'external_http_worker' && externalWorkerUrl
            ? 'external_http_worker'
            : 'local_node_child',
        createdAtIso: nowIso,
        updatedAtIso: nowIso,
        finishedAtIso: null,
        policyInitSeed,
        worldConfigId,
        domainLabel: worldCfg?.domainConfig.label ?? worldConfigId,
        s0Gate: null,
        s1Gate: null,
        holdoutS0SuccessRate: null,
        holdoutS1SuccessRate: null,
        worldModelGainPct: null,
        worldModelOodValidated: null,
        errorMessage: null,
        artifactDir: runDir,
      };
      await store.saveJob(job);

      if (requestedTarget === 'external_http_worker') {
        if (!externalWorkerUrl) {
          job.status = 'failed';
          job.finishedAtIso = new Date().toISOString();
          job.updatedAtIso = job.finishedAtIso;
          job.errorMessage =
            'EXTERNAL_WORKER_URL is not configured on this server. Set it in environment or use local worker.';
          await store.saveJob(job);
          await store.appendLog(runId, `[Worker] ${job.errorMessage}`);
          res.status(400).json({error: job.errorMessage, job});
          return;
        }

        await store.appendLog(
          runId,
          `[Worker] Forwarding training run ${runId} to configured external worker provider...`,
        );
        try {
          const extResp = await fetch(`${externalWorkerUrl.replace(/\/$/, '')}/runs`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              ...(externalWorkerToken ? {Authorization: `Bearer ${externalWorkerToken}`} : {}),
            },
            body: JSON.stringify({
              runId,
              preset,
              policyInitSeed,
              worldConfig: worldCfg?.domainConfig,
            }),
          });
          if (!extResp.ok) {
            throw new Error(`External worker returned HTTP ${extResp.status}`);
          }
          res.status(202).json({job});
          return;
        } catch (err) {
          job.status = 'failed';
          job.finishedAtIso = new Date().toISOString();
          job.updatedAtIso = job.finishedAtIso;
          job.errorMessage = err instanceof Error ? err.message : String(err);
          await store.saveJob(job);
          await store.appendLog(runId, `[Worker] External dispatch failed: ${job.errorMessage}`);
          res.status(502).json({error: job.errorMessage, job});
          return;
        }
      }

      await store.appendLog(
        runId,
        `[Server] Spawning local Rapier3D training runner (preset=${preset}, seed=${policyInitSeed}, domain=${job.domainLabel})...`,
      );

      const cliScript = path.resolve('src/experiments/runS0Cli.ts');
      const childEnv: NodeJS.ProcessEnv = {
        ...process.env,
        VIVI_RUN_ID: runId,
        VIVI_RUN_OUT_DIR: runDir,
        VIVI_QUICK_MODE: preset === 'quick' ? '1' : '0',
        VIVI_POLICY_INIT_SEED: String(policyInitSeed),
        VIVI_WRITE_PUBLIC: options.writePublicOnRun === false ? '0' : '1',
        ...(worldCfg
          ? {VIVI_WORLD_CFG_JSON: JSON.stringify(worldCfg.domainConfig)}
          : {}),
      };

      const child = spawn(
        process.execPath,
        ['--experimental-strip-types', cliScript],
        {
          cwd: path.resolve('.'),
          env: childEnv,
          stdio: ['ignore', 'pipe', 'pipe'],
        },
      );
      activeProcesses.set(runId, child);

      child.stdout?.on('data', (chunk: Buffer) => {
        void store.appendLog(runId, chunk.toString('utf8'));
      });
      child.stderr?.on('data', (chunk: Buffer) => {
        void store.appendLog(runId, `[stderr] ${chunk.toString('utf8')}`);
      });

      child.on('exit', async (code, signal) => {
        activeProcesses.delete(runId);
        const current = await store.readJob(runId);
        if (!current) return;
        const doneIso = new Date().toISOString();
        if (current.status === 'cancelled') {
          await store.appendLog(runId, `[Server] Process exited after cancellation (signal=${signal ?? 'none'}).`);
          return;
        }

        if (code === 0) {
          try {
            const reportRaw = await fs.readFile(path.join(runDir, 'run_report.json'), 'utf8');
            const bundle = JSON.parse(reportRaw) as RunBundleArtifact;
            const completedJob = store.jobFromBundle(bundle, runDir, preset);
            completedJob.createdAtIso = current.createdAtIso;
            completedJob.worldConfigId = current.worldConfigId;
            await store.saveJob(completedJob);
            await store.appendLog(runId, `[Server] Run ${runId} completed cleanly (exit=0).`);
            return;
          } catch (readErr) {
            current.status = 'failed';
            current.errorMessage =
              readErr instanceof Error ? readErr.message : 'Missing run_report.json';
          }
        } else {
          current.status = 'failed';
          current.errorMessage = `Worker exited with code=${String(code)} signal=${String(signal)}`;
        }
        current.updatedAtIso = doneIso;
        current.finishedAtIso = doneIso;
        await store.saveJob(current);
        await store.appendLog(runId, `[Server] ${current.errorMessage}`);
      });

      res.status(202).json({job});
    } catch (err) {
      res.status(500).json({error: err instanceof Error ? err.message : String(err)});
    }
  });

  app.post('/api/runs/import', async (req: Request, res: Response) => {
    try {
      const payload = req.body as RunBundleArtifact;
      const result = await store.importRunBundle(payload);
      res.status(201).json(result);
    } catch (err) {
      res.status(400).json({error: err instanceof Error ? err.message : String(err)});
    }
  });

  app.get('/api/runs/:runId', async (req: Request, res: Response) => {
    const runId = String(req.params.runId ?? '');
    const detail = await store.getRunDetail(runId);
    if (!detail) {
      res.status(404).json({error: `Run ${runId} not found`});
      return;
    }
    res.json(detail);
  });

  app.post('/api/runs/:runId/cancel', async (req: Request, res: Response) => {
    const runId = String(req.params.runId ?? '');
    const job = await store.readJob(runId);
    if (!job) {
      res.status(404).json({error: `Run ${runId} not found`});
      return;
    }
    const child = activeProcesses.get(runId);
    job.status = 'cancelled';
    job.updatedAtIso = new Date().toISOString();
    job.finishedAtIso = job.updatedAtIso;
    job.errorMessage = 'Cancelled by operator.';
    await store.saveJob(job);
    await store.appendLog(runId, '[Server] Operator requested run cancellation.');

    if (child && !child.killed) {
      child.kill('SIGTERM');
      setTimeout(() => {
        if (activeProcesses.has(runId)) {
          child.kill('SIGKILL');
        }
      }, 1500);
    }
    res.json({job});
  });

  app.get('/api/runs/:runId/logs', async (req: Request, res: Response) => {
    const runId = String(req.params.runId ?? '');
    const job = await store.readJob(runId);
    if (!job) {
      res.status(404).json({error: `Run ${runId} not found`});
      return;
    }
    const logs = await store.readLogs(runId);
    res.json({runId, status: job.status, logs});
  });

  app.get('/api/runs/:runId/artifacts', async (req: Request, res: Response) => {
    const runId = String(req.params.runId ?? '');
    const job = await store.readJob(runId);
    if (!job) {
      res.status(404).json({error: `Run ${runId} not found`});
      return;
    }
    const artifacts = await store.listRunArtifacts(runId);
    res.json({runId, artifacts});
  });

  app.get('/api/runs/:runId/export', async (req: Request, res: Response) => {
    const runId = String(req.params.runId ?? '');
    const detail = await store.getRunDetail(runId);
    if (!detail || !detail.bundle) {
      res.status(404).json({error: `Exportable RunBundle for ${runId} not found`});
      return;
    }
    res.setHeader('Content-Disposition', `attachment; filename="${runId}_bundle.json"`);
    res.json({
      exportedAtIso: new Date().toISOString(),
      sha256Sums: detail.sha256Sums,
      bundle: detail.bundle,
    });
  });

  app.get('/api/configs/body', async (_req: Request, res: Response) => {
    const configs = await store.listBodyConfigs();
    res.json({configs});
  });

  app.post('/api/configs/body', async (req: Request, res: Response) => {
    const body = req.body as {name?: string; version?: string; notes?: string; id?: string; massNotes?: string};
    if (!body?.name || typeof body.name !== 'string') {
      res.status(400).json({error: 'BodyConfig requires a non-empty name.'});
      return;
    }
    const record = await store.saveBodyConfig({
      id: body.id,
      name: body.name,
      version: body.version,
      notes: body.notes,
      massNotes: body.massNotes,
    });
    res.status(201).json({config: record});
  });

  app.get('/api/configs/world', async (_req: Request, res: Response) => {
    const configs = await store.listWorldConfigs();
    res.json({configs});
  });

  app.post('/api/configs/world', async (req: Request, res: Response) => {
    const body = req.body as {
      id?: string;
      name?: string;
      version?: string;
      isOod?: boolean;
      notes?: string;
      domainConfig?: Record<string, unknown>;
    };
    if (!body?.name || typeof body.name !== 'string') {
      res.status(400).json({error: 'WorldConfig requires a non-empty name.'});
      return;
    }
    const record = await store.saveWorldConfig({
      id: body.id,
      name: body.name,
      version: body.version,
      isOod: Boolean(body.isOod),
      notes: body.notes,
      domainConfig: body.domainConfig as never,
    });
    res.status(201).json({config: record});
  });

  const shutdown = async (): Promise<void> => {
    for (const [id, child] of activeProcesses.entries()) {
      child.kill('SIGTERM');
      activeProcesses.delete(id);
    }
  };

  return {app, store, activeProcesses, shutdown};
}
