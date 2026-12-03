import type {RunBundleArtifact} from '../experiments/runBundle.ts';
import type {DomainRandomizationConfig} from '../physics/environmentInterface.ts';

export type RunJobStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted_restart';

export type WorkerTargetKind = 'local_node_child' | 'external_http_worker';

export interface BodyConfigRecord {
  id: string;
  name: string;
  version: string;
  createdAtIso: string;
  dofCount: number;
  upperArmLengthM: number;
  forearmLengthM: number;
  shoulderHalfWidthM: number;
  massNotes: string;
  notes: string;
  lockedContract: true;
  originTag: 'measured_vrm_geometry' | 'provisional_engineering' | 'user_configured';
}

export interface WorldConfigRecord {
  id: string;
  name: string;
  version: string;
  createdAtIso: string;
  isOod: boolean;
  domainConfig: DomainRandomizationConfig;
  notes: string;
}

export interface RunJobRecord {
  runId: string;
  preset: 'quick' | 'full' | 'baseline_imported' | 'bundle_imported';
  status: RunJobStatus;
  workerTarget: WorkerTargetKind;
  createdAtIso: string;
  updatedAtIso: string;
  finishedAtIso: string | null;
  policyInitSeed: number;
  worldConfigId: string;
  domainLabel: string;
  s0Gate: 'PASS' | 'FAIL' | 'UNKNOWN' | null;
  s1Gate: 'PASS' | 'FAIL' | 'UNREACHABLE' | null;
  holdoutS0SuccessRate: number | null;
  holdoutS1SuccessRate: number | null;
  worldModelGainPct: number | null;
  worldModelOodValidated: boolean | null;
  errorMessage: string | null;
  artifactDir: string;
}

export interface RunDetailResponse {
  job: RunJobRecord;
  bundle: RunBundleArtifact | null;
  sha256Sums: Record<string, unknown> | null;
  artifacts: Array<{name: string; sizeBytes: number; sha256: string}>;
}

export interface WorkerProviderStatus {
  localWorkerAvailable: boolean;
  externalWorkerConfigured: boolean;
  externalWorkerUrlRedacted: string | null;
  activeRunningCount: number;
  storageDir: string;
  nodeVersion: string;
}

export interface StartRunRequest {
  preset?: 'quick' | 'full';
  worldConfigId?: string;
  policyInitSeed?: number;
  workerTarget?: WorkerTargetKind;
  writePublicBrowserBundle?: boolean;
}
