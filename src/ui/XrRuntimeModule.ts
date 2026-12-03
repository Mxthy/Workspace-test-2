import type {ViviSpatialTestbed} from '../xr/ViviSpatialTestbed.ts';
import {
  el,
  makeBtn,
  makeSectionHeader,
  type WorkbenchContext,
} from './workbenchHelpers.ts';

export class XrRuntimeModule {
  readonly root = el('div', 'wb-module');
  private readonly avatarStatus = el('div', 'wb-inline-note');
  private readonly ghostToggle = el('input') as HTMLInputElement;
  private readonly cardsToggle = el('input') as HTMLInputElement;
  private readonly matrixBody = el('tbody');

  constructor(
    private readonly testbed: ViviSpatialTestbed,
    private readonly ctx: WorkbenchContext,
  ) {
    this.build();
  }

  private build(): void {
    this.root.appendChild(
      makeSectionHeader(
        'XR & Vivi Embodiment Runtime (WebXR / Quest 3 Adapter Readiness)',
        'Demo',
        'Visual VRM skins drive aesthetics only; coupled 12-DoF Rapier physics remains authoritative.',
      ),
    );

    const avatarCard = el('div', 'wb-card');
    avatarCard.appendChild(
      makeSectionHeader('Hot-Swappable Local .VRM / .GLB Skin Loader', 'Configured'),
    );

    const row = el('div', 'wb-btn-row');
    const fileLabel = el('label', 'wb-btn wb-btn-primary wb-file-btn', 'Load Local .VRM / .GLB');
    const fileInput = el('input', 'sr-only') as HTMLInputElement;
    fileInput.type = 'file';
    fileInput.accept = '.vrm,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp';
    fileInput.multiple = true;
    fileInput.addEventListener('change', async () => {
      const files = fileInput.files ? Array.from(fileInput.files) : [];
      fileInput.value = '';
      if (files.length === 0) return;
      this.avatarStatus.textContent = `Loading ${files[0].name}...`;
      try {
        const rep = await this.testbed.loadAvatarFile(files);
        this.avatarStatus.textContent = `${rep.avatarName} -> ${rep.status} (warnings: ${rep.warnings.length})`;
      } catch (e) {
        this.avatarStatus.textContent = `Avatar load error: ${e instanceof Error ? e.message : String(e)}`;
      }
    });
    fileLabel.appendChild(fileInput);

    row.append(
      fileLabel,
      makeBtn('Revert to Procedural Vivi', () => {
        this.testbed.revertAvatar();
        this.avatarStatus.textContent = 'Reverted to Procedural DCs_Vivi_n_v01 rig.';
      }),
      makeBtn('Audio Spatial Ping', () => this.testbed.triggerAudioCue()),
    );

    const toggles = el('div', 'wb-form-row');
    this.ghostToggle.type = 'checkbox';
    this.ghostToggle.addEventListener('change', () => {
      this.testbed.setColliderGhostsVisible(this.ghostToggle.checked);
    });
    const ghostLabel = el('label', 'wb-check-row');
    ghostLabel.append(this.ghostToggle, el('span', undefined, 'Show Rapier Collider Ghosts'));

    this.cardsToggle.type = 'checkbox';
    this.cardsToggle.checked = true;
    this.cardsToggle.addEventListener('change', () => {
      this.testbed.setSpatialCardsVisible(this.cardsToggle.checked);
    });
    const cardsLabel = el('label', 'wb-check-row');
    cardsLabel.append(this.cardsToggle, el('span', undefined, 'Show In-Scene 3D XR UI Cards'));

    toggles.append(ghostLabel, cardsLabel);
    avatarCard.append(row, this.avatarStatus, toggles);
    this.root.appendChild(avatarCard);

    // Quest 3 / Android XR Hardware Honesty Matrix
    const xrCard = el('div', 'wb-card');
    xrCard.appendChild(
      makeSectionHeader(
        'Quest 3 / Android XR Target Readiness Matrix',
        'Unvalidated',
        'Distinguishes verified Desktop/Simulator execution from unvalidated on-device hardware testing.',
      ),
    );
    const table = el('table', 'wb-table');
    table.innerHTML = '<thead><tr><th>Capability</th><th>Adapter Layer</th><th>Verification Status</th></tr></thead>';
    table.appendChild(this.matrixBody);
    xrCard.appendChild(table);
    this.root.appendChild(xrCard);
  }

  update(): void {
    const view = this.ctx.getTelemetry();
    if (!view) return;
    this.ghostToggle.checked = view.showColliders;
    if (!this.avatarStatus.textContent) {
      this.avatarStatus.textContent = `Active Rig: ${view.avatarName} (${view.vrmCalibration.status})`;
    }

    const q = view.questAdapter;
    this.matrixBody.innerHTML = `
      <tr>
        <td>Desktop / Headless Software WebGL</td>
        <td class="mono-num">xrblocks + Three.js ACES</td>
        <td>[Measured] Verified in Browser & Simulator</td>
      </tr>
      <tr>
        <td>50 Hz Worker + Orb Manipulation</td>
        <td class="mono-num">${q.environmentContract}</td>
        <td>[Measured] Verified via PhysicsWorkerBridge</td>
      </tr>
      <tr>
        <td>WebXR Session + Hand Joints Schema</td>
        <td class="mono-num">${q.sessionApi}</td>
        <td>[Configured] Code Ready · Hardware Unvalidated</td>
      </tr>
      <tr>
        <td>Passthrough Privacy Boundary</td>
        <td class="mono-num">Room images isolated</td>
        <td>[Configured] Never sent to motor policy</td>
      </tr>
      <tr>
        <td>Meta Quest 3 / Galaxy XR Device Loop</td>
        <td class="mono-num">${q.targetDevices.join(' / ')}</td>
        <td>[Unvalidated] No physical headset run yet</td>
      </tr>
    `;
  }
}
