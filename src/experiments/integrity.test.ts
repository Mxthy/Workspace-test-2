import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type {AddressInfo} from 'node:net';

import {
  verifyBrowserRuntimeBundle,
  verifyDatasetSplitIsolation,
  verifyRunBundleSchema,
  type BrowserRuntimeBundle,
  type RunBundleArtifact,
} from './runBundle.ts';
import {LabPersistenceStore} from '../services/labPersistence.ts';
import {createLabServerApp} from '../services/labServerApp.ts';

test('verifyDatasetSplitIsolation detects overlapping seeds and approves disjoint manifests', () => {
  const ok = verifyDatasetSplitIsolation({
    s0TrainSeedBase: 10000,
    s0CalibrationSeedBase: 810000,
    s0ValSeedBase: 850000,
    s0HoldoutSeedBase: 970000,
    s1TrainSeedBase: 210000,
    s1ValSeedBase: 870000,
    s1HoldoutSeedBase: 990000,
    wmTrainSeedBase: 40000,
    wmValSeedBase: 45000,
    wmHoldoutIdSeedBase: 49000,
    wmHoldoutOodSeedBase: 53000,
    selectorSeed: 6060,
    disjointVerified: true,
  });
  assert.equal(ok.disjoint, true);

  const overlap = verifyDatasetSplitIsolation({
    s0TrainSeedBase: 10000,
    s0CalibrationSeedBase: 10100,
    s0ValSeedBase: 850000,
    s0HoldoutSeedBase: 970000,
    s1TrainSeedBase: 210000,
    s1ValSeedBase: 870000,
    s1HoldoutSeedBase: 990000,
    wmTrainSeedBase: 40000,
    wmValSeedBase: 45000,
    wmHoldoutIdSeedBase: 49000,
    wmHoldoutOodSeedBase: 53000,
    selectorSeed: 6060,
    disjointVerified: false,
  });
  assert.equal(overlap.disjoint, false);
  assert.ok(overlap.collisions.length > 0);
});

test('verifyBrowserRuntimeBundle flags missing calibration rates cleanly without failing', () => {
  const bundle = {
    runId: 'test_run',
    timestampIso: new Date().toISOString(),
    bundleSha256: 'abc123',
    curriculumGate: {stages: {S0: 'PASS', S1: 'FAIL', S2: 'UNIMPLEMENTED', S3: 'UNIMPLEMENTED', S4: 'UNIMPLEMENTED', S5: 'UNIMPLEMENTED'}, s0Passed: true, failures: []},
    holdoutSuccessRate: 0.9,
    minPerJointSuccessRate: 0.8,
    worldModelHoldoutMse: 0.001,
    worldModelGainVsPersistencePct: 60,
    counterfactualCosine: 0.85,
    s0Policy: {wz: [1]},
    worldModel: {wz: [1]},
  } as unknown as BrowserRuntimeBundle;

  const res = verifyBrowserRuntimeBundle(bundle);
  assert.equal(res.valid, true);
  assert.ok(res.warnings.some((w) => w.includes('uniform prior')));
});

test('LabPersistenceStore and Express REST API persist configs, reject corrupt bundles, and recover stale jobs', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'vivi-lab-test-'));
  const store = new LabPersistenceStore(tmpDir, path.resolve('nonexistent-baseline-dir'));
  await store.init();

  // Simulate interrupted running job before restart
  await store.saveJob({
    runId: 'stale_job_1',
    preset: 'quick',
    status: 'running',
    workerTarget: 'local_node_child',
    createdAtIso: new Date().toISOString(),
    updatedAtIso: new Date().toISOString(),
    finishedAtIso: null,
    policyInitSeed: 1,
    worldConfigId: 'nominal_id',
    domainLabel: 'nominal_id',
    s0Gate: null,
    s1Gate: null,
    holdoutS0SuccessRate: null,
    holdoutS1SuccessRate: null,
    worldModelGainPct: null,
    worldModelOodValidated: null,
    errorMessage: null,
    artifactDir: store.getRunDir('stale_job_1'),
  });

  // Re-init store & start Express app
  const ctx = await createLabServerApp({store: new LabPersistenceStore(tmpDir, path.resolve('nonexistent'))});
  const server = ctx.app.listen(0, '127.0.0.1');
  await new Promise<void>((resolve, reject) => {
    server.once('listening', () => resolve());
    server.once('error', reject);
  });
  const addr = server.address() as AddressInfo;
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    const staleResp = await fetch(`${baseUrl}/api/runs/stale_job_1`);
    assert.equal(staleResp.status, 200);
    const staleJson = (await staleResp.json()) as {job: {status: string}};
    assert.equal(staleJson.job.status, 'interrupted_restart');

    const healthResp = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthResp.status, 200);

    const saveWorldResp = await fetch(`${baseUrl}/api/configs/world`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        name: 'moon_low_gravity',
        isOod: true,
        domainConfig: {gravityY: -1.62, label: 'moon_low_gravity'},
      }),
    });
    assert.equal(saveWorldResp.status, 201);

    const worldsResp = await fetch(`${baseUrl}/api/configs/world`);
    const worldsJson = (await worldsResp.json()) as {configs: Array<{domainConfig: {gravityY: number}}>};
    assert.ok(worldsJson.configs.some((c) => Math.abs(c.domainConfig.gravityY + 1.62) < 1e-6));

    // Reject invalid bundle import
    const badImport = await fetch(`${baseUrl}/api/runs/import`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({runId: 'broken'}),
    });
    assert.equal(badImport.status, 400);

    // Schema validator sanity check
    const schemaBad = verifyRunBundleSchema({runId: 'x'} as RunBundleArtifact);
    assert.equal(schemaBad.valid, false);
  } finally {
    await ctx.shutdown();
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await fs.rm(tmpDir, {recursive: true, force: true});
  }
});
