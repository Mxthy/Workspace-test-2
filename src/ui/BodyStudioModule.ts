import type {LabApiClient} from '../services/labApiClient.ts';
import type {BodyConfigRecord} from '../services/labTypes.ts';
import {
  VIVI_ANTHROPOMETRY,
  VIVI_JOINTS,
  VIVI_SENSOR_CHANNELS,
} from '../sim/viviContract.ts';
import {
  el,
  fmtNum,
  makeBtn,
  makeSectionHeader,
  makeTag,
  type WorkbenchContext,
} from './workbenchHelpers.ts';

const SEVEN_LAYER_STACK: Array<{layer: string; impl: string; status: string}> = [
  {layer: '1. VRM / Visual Skin Layer', impl: 'ViviAvatarRig (visualSkinOnly=true)', status: 'Measured fit + calibration check'},
  {layer: '2. Humanoid Retargeting Layer', impl: 'vrmCalibration.ts bone mapping', status: 'Explicit missing-bone warnings'},
  {layer: '3. Canonical 12-DoF Contract', impl: 'VIVI_JOINTS (2 Neck + 5L + 5R)', status: 'Invariant physics geometry'},
  {layer: '4. Coupled Rapier3D Physics', impl: 'CoupledRapierBody + RapierUpperBodyEnv', status: 'Real 50 Hz joints + manifolds'},
  {layer: '5. Actuator Clamp & PD Pipeline', impl: 'Req -> Masked -> TorqueNm -> Norm', status: '4-stage readback trace'},
  {layer: '6. Delayed Sensor Pipeline', impl: 'packSensorPacket39D + ring buffer', status: 'Configurable delay & Gaussian noise'},
  {layer: '7. Learned Checkpoints Layer', impl: 'RecurrentS0 + S1 + RecurrentWorldModel', status: 'Zero-diff JSON reload parity'},
];

export class BodyStudioModule {
  readonly root = el('div', 'wb-module');
  private readonly jointsBody = el('tbody');
  private readonly sensorBody = el('tbody');
  private readonly vrmCard = el('div', 'wb-card');
  private readonly configList = el('div', 'wb-kv-grid');
  private readonly configName = el('input', 'wb-input') as HTMLInputElement;
  private readonly configVersion = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly configNotes = el('input', 'wb-input') as HTMLInputElement;
  private readonly saveMsg = el('div', 'wb-inline-note');

  private bodyConfigs: BodyConfigRecord[] = [];

  constructor(
    private readonly api: LabApiClient,
    private readonly ctx: WorkbenchContext,
  ) {
    this.build();
  }

  private build(): void {
    this.root.appendChild(
      makeSectionHeader(
        'Body & Sensors Studio (12-DoF Coupled Contract)',
        'Configured',
        `Arm lengths from ${VIVI_ANTHROPOMETRY.measurementSource}; joint dynamics & sensors streamed live from Rapier3D.`,
      ),
    );

    // 7-Layer Separation Stack
    const stackCard = el('div', 'wb-card');
    stackCard.appendChild(
      makeSectionHeader(
        '7-Layer Embodiment Separation',
        'Configured',
        'Visual VRM skins never alter Rapier collider geometry or link inertia.',
      ),
    );
    const stackTable = el('table', 'wb-table');
    stackTable.innerHTML = '<thead><tr><th>Layer</th><th>Module</th><th>Contract Guarantee</th></tr></thead>';
    const stackTbody = el('tbody');
    for (const row of SEVEN_LAYER_STACK) {
      const tr = el('tr');
      tr.innerHTML = `<td>${row.layer}</td><td class="mono-num">${row.impl}</td><td>${row.status}</td>`;
      stackTbody.appendChild(tr);
    }
    stackTable.appendChild(stackTbody);
    stackCard.appendChild(stackTable);
    this.root.appendChild(stackCard);

    // Live 12-DoF Joints Contract + Readback
    const jointsCard = el('div', 'wb-card');
    jointsCard.appendChild(
      makeSectionHeader('12-DoF Joints Contract & Live Physics State', 'Measured'),
    );
    const jWrap = el('div', 'wb-table-wrap');
    const jTable = el('table', 'wb-table');
    jTable.innerHTML = `
      <thead>
        <tr>
          <th>Joint</th>
          <th>Range (rad)</th>
          <th>Max τ (Nm)</th>
          <th>kp / kd</th>
          <th>Live q (rad)</th>
          <th>Sensor q</th>
          <th>Applied τ</th>
        </tr>
      </thead>
    `;
    jTable.appendChild(this.jointsBody);
    jWrap.appendChild(jTable);
    jointsCard.appendChild(jWrap);
    this.root.appendChild(jointsCard);

    // 10 Sensor Channels
    const sensorCard = el('div', 'wb-card');
    sensorCard.appendChild(
      makeSectionHeader('Ego Sensor Channels (Strict Proxy vs Physics Transparency)', 'Configured'),
    );
    const sWrap = el('div', 'wb-table-wrap');
    const sTable = el('table', 'wb-table');
    sTable.innerHTML = `
      <thead>
        <tr><th>Channel</th><th>Dim</th><th>Origin</th><th>Frame</th><th>Rate</th><th>Delay</th><th>Type</th></tr>
      </thead>
    `;
    for (const ch of VIVI_SENSOR_CHANNELS) {
      const tr = el('tr');
      tr.innerHTML = `
        <td class="mono-num">${ch.id}</td>
        <td class="mono-num">${ch.dim}</td>
        <td class="mono-num">${ch.origin}</td>
        <td class="mono-num">${ch.coordinateFrame}</td>
        <td class="mono-num">${ch.rateHz} Hz</td>
        <td class="mono-num">${ch.delaySteps}</td>
        <td>${ch.isProxy ? '[Proxy]' : '[Direct Physics]'}</td>
      `;
      this.sensorBody.appendChild(tr);
    }
    sTable.appendChild(this.sensorBody);
    sWrap.appendChild(sTable);
    sensorCard.appendChild(sWrap);
    this.root.appendChild(sensorCard);

    // VRM Calibration + Versioned BodyConfigs
    this.root.appendChild(this.vrmCard);

    const cfgCard = el('div', 'wb-card');
    cfgCard.appendChild(
      makeSectionHeader('Versioned Body Configurations', 'Configured'),
    );
    const form = el('div', 'wb-form-row');
    this.configName.placeholder = 'Preset name (e.g. Vivi Research v2.1)';
    this.configVersion.placeholder = '2.1.0';
    this.configVersion.value = '2.1.0';
    this.configNotes.placeholder = 'Anthropometric or sensor note';
    form.append(this.configName, this.configVersion, this.configNotes);

    const saveBtn = makeBtn('Save BodyConfig Version', () => void this.saveConfig(), 'primary');
    cfgCard.append(form, saveBtn, this.saveMsg, this.configList);
    this.root.appendChild(cfgCard);
  }

  private async saveConfig(): Promise<void> {
    const name = this.configName.value.trim();
    if (!name) {
      this.saveMsg.textContent = 'Enter a BodyConfig name first.';
      return;
    }
    try {
      const saved = await this.api.saveBodyConfig({
        name,
        version: this.configVersion.value.trim() || '2.1.0',
        notes: this.configNotes.value.trim(),
      });
      this.configName.value = '';
      this.configNotes.value = '';
      this.saveMsg.textContent = `Saved ${saved.id} (${saved.version}).`;
      await this.syncConfigs();
    } catch (e) {
      this.saveMsg.textContent = `Save failed: ${e instanceof Error ? e.message : String(e)}`;
    }
  }

  async syncConfigs(): Promise<void> {
    this.bodyConfigs = await this.api.listBodyConfigs();
    this.configList.innerHTML = '';
    for (const c of this.bodyConfigs) {
      const box = el('div', 'wb-kv-item mono-num');
      box.append(
        el('span', 'wb-kv-k', `${c.name} (v${c.version})`),
        el(
          'span',
          'wb-kv-v',
          `arms ${c.upperArmLengthM}/${c.forearmLengthM} m · ${c.dofCount} DoF · ${c.originTag}`,
        ),
      );
      this.configList.appendChild(box);
    }
  }

  update(): void {
    const view = this.ctx.getTelemetry();
    const snap = view?.snapshot;
    const sensor = view?.delayedSensor;
    const act = view?.actionRecord;

    this.jointsBody.innerHTML = '';
    for (let i = 0; i < VIVI_JOINTS.length; i++) {
      const spec = VIVI_JOINTS[i];
      const tr = el('tr');
      tr.innerHTML = `
        <td class="mono-num">${spec.id}</td>
        <td class="mono-num">[${spec.minRad.toFixed(2)}, ${spec.maxRad.toFixed(2)}]</td>
        <td class="mono-num">${spec.maxTorque.toFixed(2)}</td>
        <td class="mono-num">${spec.kp.toFixed(1)} / ${spec.kd.toFixed(2)}</td>
        <td class="mono-num">${fmtNum(snap?.qpos[i], 3)}</td>
        <td class="mono-num">${fmtNum(sensor?.qpos[i], 3)}</td>
        <td class="mono-num">${fmtNum(act?.appliedTorqueNm[i], 2)}</td>
      `;
      this.jointsBody.appendChild(tr);
    }

    this.vrmCard.innerHTML = '';
    const vrm = view?.vrmCalibration;
    this.vrmCard.appendChild(
      makeSectionHeader(
        'VRM / Avatar Calibration Diagnostic',
        vrm && vrm.missingBones.length === 0 ? 'Measured' : 'Unvalidated',
      ),
    );
    if (vrm) {
      const meta = el('div', 'wb-kv-grid mono-num');
      const items: Array<[string, string]> = [
        ['Avatar', vrm.avatarName],
        ['Status', `${vrm.status} (visualSkinOnly=${String(vrm.visualSkinOnly)})`],
        ['Matched Bones', `${vrm.matchedBones.length} (${vrm.matchedBones.join(', ') || 'none'})`],
        ['Missing Bones', vrm.missingBones.length ? vrm.missingBones.join(', ') : 'None'],
        ['Measured Upper/Forearm', `${fmtNum(vrm.measuredUpperArmM, 4)} / ${fmtNum(vrm.measuredForearmM, 4)} m`],
        ['Max Segment Deviation', vrm.maxSegmentDeviationPct !== null ? `${vrm.maxSegmentDeviationPct.toFixed(1)}%` : '--'],
      ];
      for (const [k, v] of items) {
        const box = el('div', 'wb-kv-item');
        box.append(el('span', 'wb-kv-k', k), el('span', 'wb-kv-v', v));
        meta.appendChild(box);
      }
      this.vrmCard.appendChild(meta);
      if (vrm.warnings.length > 0) {
        const warnRow = el('div', 'wb-warn-line');
        warnRow.append(makeTag('Failed', 'Warning'), el('span', undefined, vrm.warnings.join(' | ')));
        this.vrmCard.appendChild(warnRow);
      }
    }
  }
}
