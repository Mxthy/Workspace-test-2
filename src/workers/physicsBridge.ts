import type {
  BrowserRuntimeBundle,
  CounterfactualInterventionTrial,
} from '../experiments/runBundle.ts';
import type {DomainRandomizationConfig} from '../physics/environmentInterface.ts';
import type {EgoStateSnapshot, PolicyMode, Vec3Tuple} from '../sim/viviContract.ts';
import type {
  WorkerInboundMessage,
  WorkerOutboundMessage,
  WorkerTelemetryFrame,
} from './physicsWorker.ts';

export type WorkerStatus = 'initializing' | 'ready' | 'error' | 'disposed';

export class PhysicsWorkerBridge {
  private worker: Worker | null = null;
  private status: WorkerStatus = 'initializing';
  private errorMessage: string | null = null;
  private latestFrame: WorkerTelemetryFrame | null = null;
  private frameQueue: WorkerTelemetryFrame[] = [];
  private latestCounterfactualTrial: CounterfactualInterventionTrial | null = null;
  private pendingBundle: BrowserRuntimeBundle | null = null;
  private readonly onStatusChange?: (status: WorkerStatus, error?: string) => void;

  constructor(
    onStatusChange?: (status: WorkerStatus, error?: string) => void,
  ) {
    this.onStatusChange = onStatusChange;
  }

  start(rigOrigin: Vec3Tuple, orbPos: Vec3Tuple): void {
    if (this.worker) return;
    this.status = 'initializing';
    this.onStatusChange?.('initializing');

    this.worker = new Worker(new URL('./physicsWorker.ts', import.meta.url), {
      type: 'module',
    });

    this.worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data;
      if (msg.type === 'ready') {
        this.status = 'ready';
        this.errorMessage = null;
        if (this.pendingBundle) {
          this.post({type: 'loadBundle', bundle: this.pendingBundle});
        }
        this.onStatusChange?.('ready');
      } else if (msg.type === 'error') {
        this.status = 'error';
        this.errorMessage = msg.message;
        this.onStatusChange?.('error', msg.message);
      } else if (msg.type === 'snapshot') {
        this.latestFrame = msg.frame;
        if (this.frameQueue.length > 8) {
          this.frameQueue.shift();
        }
        this.frameQueue.push(msg.frame);
      } else if (msg.type === 'counterfactualResult') {
        this.latestCounterfactualTrial = msg.trial;
        this.onStatusChange?.(this.status);
      }
    };

    this.worker.onerror = (err) => {
      this.status = 'error';
      this.errorMessage = err.message || 'Physics worker crashed';
      this.onStatusChange?.('error', this.errorMessage);
    };

    this.post({type: 'init', rigOrigin, orbPos});
  }

  getStatus(): WorkerStatus {
    return this.status;
  }

  getError(): string | null {
    return this.errorMessage;
  }

  getLatestFrame(): WorkerTelemetryFrame | null {
    return this.latestFrame;
  }

  getLatestSnapshot(): EgoStateSnapshot | null {
    return this.latestFrame?.snapshot ?? null;
  }

  getLatestCounterfactualTrial(): CounterfactualInterventionTrial | null {
    return this.latestCounterfactualTrial;
  }

  drainFrames(): WorkerTelemetryFrame[] {
    if (this.frameQueue.length === 0) return [];
    const out = this.frameQueue;
    this.frameQueue = [];
    return out;
  }

  loadBundle(bundle: BrowserRuntimeBundle): void {
    this.pendingBundle = bundle;
    if (this.status === 'ready') {
      this.post({type: 'loadBundle', bundle});
    }
  }

  setMode(mode: PolicyMode): void {
    this.post({type: 'setMode', mode});
  }

  setDomainMode(ood: boolean): void {
    this.post({type: 'setDomainMode', ood});
  }

  setCustomDomainConfig(config: Partial<DomainRandomizationConfig>, isOod: boolean): void {
    this.post({type: 'setCustomDomainConfig', config, isOod});
  }

  setExperimentalOodMpc(enabled: boolean): void {
    this.post({type: 'setExperimentalOodMpc', enabled});
  }

  setGainScale(gainScale: number): void {
    this.post({type: 'setGainScale', gainScale});
  }

  setOrbTarget(pos: Vec3Tuple, grabbed: boolean): void {
    this.post({type: 'setOrbTarget', pos, grabbed});
  }

  pulseContact(zoneIndex: number): void {
    this.post({type: 'pulseContact', zoneIndex});
  }

  perturbArm(side: 'left' | 'right'): void {
    this.post({type: 'perturbArm', side});
  }

  triggerAudio(pos: Vec3Tuple): void {
    this.post({type: 'triggerAudio', pos});
  }

  runCounterfactualTest(jointIndex?: number): void {
    this.post({type: 'runCounterfactualTest', jointIndex});
  }

  reset(): void {
    this.latestCounterfactualTrial = null;
    this.post({type: 'reset'});
  }

  private post(message: WorkerInboundMessage): void {
    this.worker?.postMessage(message);
  }

  dispose(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.status = 'disposed';
  }
}
