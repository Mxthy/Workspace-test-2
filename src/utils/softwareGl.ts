import type * as THREE from 'three';

/**
 * Detects CPU/software WebGL renderers (SwiftShader, llvmpipe, WARP)
 * from the WebGL2 renderer string so rendering cost and frame pacing
 * can adapt without changing scene contents, layout, or simulation logic.
 */
export function detectSoftwareWebGL(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

export interface SoftwareLoopHandle {
  stop: () => void;
}

/**
 * Schedules a continuous render loop with WebGL2 fenceSync + 80 ms pause
 * so software-WebGL headless Chromium never starves the main thread.
 */
export function startSoftwarePacedLoop(
  renderer: THREE.WebGLRenderer,
  onStep: (dtMs: number) => void,
): SoftwareLoopHandle {
  let stopped = false;
  let timerId = 0;
  let lastTime = performance.now();

  const afterDraw = (cb: () => void) => {
    const gl = renderer.getContext() as WebGL2RenderingContext | null;
    if (!gl || typeof gl.fenceSync !== 'function') {
      timerId = window.setTimeout(cb, 80);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (stopped) {
        if (sync) gl.deleteSync(sync);
        return;
      }
      const state = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
      if (state === gl.UNSIGNALED) {
        timerId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        timerId = window.setTimeout(cb, 80);
      }
    };
    timerId = window.setTimeout(poll, 5);
  };

  const tick = () => {
    if (stopped) return;
    const now = performance.now();
    const dtMs = Math.min(100, Math.max(8, now - lastTime));
    lastTime = now;
    onStep(dtMs);
    afterDraw(tick);
  };

  timerId = window.setTimeout(tick, 40);

  return {
    stop: () => {
      stopped = true;
      window.clearTimeout(timerId);
    },
  };
}
