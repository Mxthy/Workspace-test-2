import * as THREE from 'three';
import * as xb from 'xrblocks';

import {WorkbenchApp} from './ui/WorkbenchApp';
import {detectSoftwareWebGL, startSoftwarePacedLoop} from './utils/softwareGl';
import {ViviSpatialTestbed} from './xr/ViviSpatialTestbed';

async function bootstrap(): Promise<void> {
  const isSoftwareGl = detectSoftwareWebGL();
  const params = new URLSearchParams(window.location.search);
  const autostart = params.get('autostart') === '1';

  const options = new xb.Options();
  options.setAppTitle('Vivi Embodied XR Testbed');
  options.setAppDescription(
    '12-DoF Rapier3D physics worker, closed-loop sensory feedback, and online causal ESM.',
  );
  options.antialias = !isSoftwareGl;
  options.enableReticles();

  if (autostart) {
    options.xrButton.enabled = false;
  } else {
    options.xrButton.showEnterSimulatorButton = true;
  }

  let workbench: WorkbenchApp | null = null;
  const testbed = new ViviSpatialTestbed(isSoftwareGl, (view) => {
    workbench?.update(view);
  });
  workbench = new WorkbenchApp(testbed);

  xb.add(testbed);
  await xb.init(options);

  const renderer = xb.core.renderer as THREE.WebGLRenderer | undefined;
  if (renderer) {
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
  }

  // On software WebGL (headless Chromium / VDI without GPU), pace the XR Blocks frame loop
  // using WebGL2 fenceSync + afterDraw so CPU rendering never starves DOM/screenshot events.
  if (isSoftwareGl && renderer) {
    xb.core.pause();
    const loop = startSoftwarePacedLoop(renderer, (dtMs) => {
      xb.core.stepFrame(dtMs);
    });
    window.addEventListener(
      'beforeunload',
      () => {
        loop.stop();
        workbench?.dispose();
      },
      {once: true},
    );
  }
}

document.addEventListener('DOMContentLoaded', () => {
  void bootstrap();
});
