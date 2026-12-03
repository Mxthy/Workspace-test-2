import {NOMINAL_DOMAIN_CONFIG, OOD_DOMAIN_CONFIG} from '../physics/environmentInterface.ts';
import type {LabApiClient} from '../services/labApiClient.ts';
import type {WorldConfigRecord} from '../services/labTypes.ts';
import type {ViviSpatialTestbed} from '../xr/ViviSpatialTestbed.ts';
import {
  el,
  fmtNum,
  makeBtn,
  makeSectionHeader,
  type WorkbenchContext,
} from './workbenchHelpers.ts';

export class WorldStudioModule {
  readonly root = el('div', 'wb-module');
  private readonly cfgSelect = el('select', 'wb-input') as HTMLSelectElement;
  private readonly labelIn = el('input', 'wb-input') as HTMLInputElement;
  private readonly gravityIn = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly massIn = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly dampIn = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly actIn = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly orbMassIn = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly noiseIn = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly delayIn = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly gainInput = el('input', 'wb-range') as HTMLInputElement;
  private readonly gainValueLabel = el('span', 'mono-num', '1.00x');
  private readonly oodCheckbox = el('input') as HTMLInputElement;
  private readonly statusNote = el('div', 'wb-inline-note');
  private readonly comparisonBody = el('tbody');

  private configs: WorldConfigRecord[] = [];

  constructor(
    private readonly testbed: ViviSpatialTestbed,
    private readonly api: LabApiClient,
    private readonly ctx: WorkbenchContext,
  ) {
    this.build();
  }

  private build(): void {
    this.root.appendChild(
      makeSectionHeader(
        'World & Physics Studio (ID / OOD / Custom Domain Randomization)',
        'Configured',
        'Mutate physical domain parameters live in the 50 Hz Rapier worker or persist versioned WorldConfigs for experiment runs.',
      ),
    );

    const card = el('div', 'wb-card');
    const topBar = el('div', 'wb-row-between');
    this.cfgSelect.setAttribute('aria-label', 'Saved World Configs');
    this.cfgSelect.addEventListener('change', () => this.populateFromSelection());

    const presetBtns = el('div', 'wb-btn-row');
    const toggleOodBtn = makeBtn(
      'Switch ID / OOD Live',
      () => {
        const cur = this.ctx.getTelemetry()?.isOodDomain ?? false;
        this.testbed.setDomainOod(!cur);
      },
      'secondary',
      'toggle-ood-btn',
    );
    presetBtns.append(this.cfgSelect, toggleOodBtn);
    topBar.appendChild(presetBtns);

    this.labelIn.value = 'custom_world';
    this.gravityIn.type = 'number';
    this.gravityIn.step = '0.1';
    this.massIn.type = 'number';
    this.massIn.step = '0.05';
    this.dampIn.type = 'number';
    this.dampIn.step = '0.05';
    this.actIn.type = 'number';
    this.actIn.step = '0.05';
    this.orbMassIn.type = 'number';
    this.orbMassIn.step = '0.1';
    this.noiseIn.type = 'number';
    this.noiseIn.step = '0.1';
    this.delayIn.type = 'number';
    this.delayIn.step = '1';
    this.delayIn.min = '0';
    this.delayIn.max = '4';
    this.oodCheckbox.type = 'checkbox';

    const grid = el('div', 'wb-form-grid');
    grid.append(
      this.field('Config Label', this.labelIn),
      this.field('Gravity Y (m/s^2)', this.gravityIn),
      this.field('Mass Scale', this.massIn),
      this.field('Damping Scale', this.dampIn),
      this.field('Actuator Scale', this.actIn),
      this.field('Orb Mass Scale', this.orbMassIn),
      this.field('Sensor Noise Scale', this.noiseIn),
      this.field('Sensor Delay Steps', this.delayIn),
    );

    const checkWrap = el('label', 'wb-check-row');
    checkWrap.append(this.oodCheckbox, el('span', undefined, 'Mark as Out-of-Distribution (OOD) Domain'));

    const gainRow = el('label', 'wb-field');
    this.gainInput.type = 'range';
    this.gainInput.min = '0.3';
    this.gainInput.max = '2.0';
    this.gainInput.step = '0.05';
    this.gainInput.value = '1.0';
    this.gainInput.setAttribute('aria-label', 'Live PD Gain Scale');
    this.gainInput.addEventListener('input', () => {
      const v = Number(this.gainInput.value);
      this.gainValueLabel.textContent = `${v.toFixed(2)}x`;
      this.testbed.setGainScale(v);
    });
    const gainTitle = el('div', 'wb-row-between');
    gainTitle.append(el('span', 'wb-field-label', 'Live PD Stiffness Gain'), this.gainValueLabel);
    gainRow.append(gainTitle, this.gainInput);

    const actions = el('div', 'wb-btn-row');
    actions.append(
      makeBtn('Apply to Live 50 Hz Worker', () => this.applyLive(), 'primary'),
      makeBtn('Save Versioned WorldConfig', () => void this.saveConfig(), 'secondary'),
    );

    card.append(topBar, grid, checkWrap, gainRow, actions, this.statusNote);
    this.root.appendChild(card);

    // Side-by-side comparison table
    const cmpCard = el('div', 'wb-card');
    cmpCard.appendChild(
      makeSectionHeader('ID vs OOD vs Active Worker Physics Comparison', 'Measured'),
    );
    const cmpTable = el('table', 'wb-table');
    cmpTable.innerHTML = `
      <thead>
        <tr><th>Parameter</th><th>Nominal ID</th><th>OOD Reference</th><th>Active Worker</th></tr>
      </thead>
    `;
    cmpTable.appendChild(this.comparisonBody);
    cmpCard.appendChild(cmpTable);
    this.root.appendChild(cmpCard);

    this.loadInputsFromConfig(NOMINAL_DOMAIN_CONFIG, false);
  }

  private field(title: string, input: HTMLElement): HTMLLabelElement {
    const f = el('label', 'wb-field');
    f.append(el('span', 'wb-field-label', title), input);
    return f;
  }

  private loadInputsFromConfig(cfg: typeof NOMINAL_DOMAIN_CONFIG, isOod: boolean): void {
    this.labelIn.value = cfg.label;
    this.gravityIn.value = String(cfg.gravityY);
    this.massIn.value = String(cfg.massScale);
    this.dampIn.value = String(cfg.dampingScale);
    this.actIn.value = String(cfg.actuatorStrengthScale);
    this.orbMassIn.value = String(cfg.orbMassScale);
    this.noiseIn.value = String(cfg.sensorNoiseScale);
    this.delayIn.value = String(cfg.sensorDelaySteps);
    this.oodCheckbox.checked = isOod;
  }

  private readInputsConfig() {
    return {
      label: this.labelIn.value.trim() || 'custom_world',
      gravityY: Number(this.gravityIn.value) || -9.81,
      massScale: Math.max(0.2, Number(this.massIn.value) || 1.0),
      dampingScale: Math.max(0.2, Number(this.dampIn.value) || 1.0),
      actuatorStrengthScale: Math.max(0.2, Number(this.actIn.value) || 1.0),
      orbMassScale: Math.max(0.2, Number(this.orbMassIn.value) || 1.0),
      sensorNoiseScale: Math.max(0, Number(this.noiseIn.value) || 1.0),
      sensorDelaySteps: Math.max(0, Math.min(4, Math.round(Number(this.delayIn.value) || 1))),
    };
  }

  private applyLive(): void {
    const cfg = this.readInputsConfig();
    this.testbed.setCustomDomainConfig(cfg, this.oodCheckbox.checked);
    this.statusNote.textContent = `Applied ${cfg.label} live to Rapier3D worker.`;
  }

  private async saveConfig(): Promise<void> {
    const cfg = this.readInputsConfig();
    try {
      const saved = await this.api.saveWorldConfig({
        name: cfg.label,
        version: '1.0.0',
        isOod: this.oodCheckbox.checked,
        domainConfig: cfg,
        notes: 'Created in World & Physics Studio',
      });
      this.statusNote.textContent = `Saved WorldConfig ${saved.id}.`;
      await this.syncConfigs();
    } catch (e) {
      this.statusNote.textContent = `Save failed: ${e instanceof Error ? e.message : String(e)}`;
    }
  }

  private populateFromSelection(): void {
    const chosen = this.configs.find((c) => c.id === this.cfgSelect.value);
    if (!chosen) return;
    this.loadInputsFromConfig(chosen.domainConfig, chosen.isOod);
  }

  async syncConfigs(): Promise<void> {
    this.configs = await this.api.listWorldConfigs();
    this.cfgSelect.innerHTML = '';
    for (const c of this.configs) {
      const opt = el('option', undefined, `${c.name} [${c.isOod ? 'OOD' : 'ID'}]`);
      opt.value = c.id;
      this.cfgSelect.appendChild(opt);
    }
  }

  update(): void {
    const view = this.ctx.getTelemetry();
    const active = view?.domainConfig ?? NOMINAL_DOMAIN_CONFIG;
    this.comparisonBody.innerHTML = '';
    const rows: Array<[string, string, string, string]> = [
      ['Label', NOMINAL_DOMAIN_CONFIG.label, OOD_DOMAIN_CONFIG.label, active.label],
      ['Mass Scale', fmtNum(NOMINAL_DOMAIN_CONFIG.massScale, 2), fmtNum(OOD_DOMAIN_CONFIG.massScale, 2), fmtNum(active.massScale, 2)],
      ['Damping Scale', fmtNum(NOMINAL_DOMAIN_CONFIG.dampingScale, 2), fmtNum(OOD_DOMAIN_CONFIG.dampingScale, 2), fmtNum(active.dampingScale, 2)],
      ['Actuator Scale', fmtNum(NOMINAL_DOMAIN_CONFIG.actuatorStrengthScale, 2), fmtNum(OOD_DOMAIN_CONFIG.actuatorStrengthScale, 2), fmtNum(active.actuatorStrengthScale, 2)],
      ['Gravity Y', fmtNum(NOMINAL_DOMAIN_CONFIG.gravityY, 2), fmtNum(OOD_DOMAIN_CONFIG.gravityY, 2), fmtNum(active.gravityY, 2)],
      ['Sensor Noise Scale', fmtNum(NOMINAL_DOMAIN_CONFIG.sensorNoiseScale, 2), fmtNum(OOD_DOMAIN_CONFIG.sensorNoiseScale, 2), fmtNum(active.sensorNoiseScale, 2)],
      ['Sensor Delay (steps)', String(NOMINAL_DOMAIN_CONFIG.sensorDelaySteps), String(OOD_DOMAIN_CONFIG.sensorDelaySteps), String(active.sensorDelaySteps)],
    ];
    for (const [k, a, b, c] of rows) {
      const tr = el('tr');
      tr.innerHTML = `<td>${k}</td><td class="mono-num">${a}</td><td class="mono-num">${b}</td><td class="mono-num">${c}</td>`;
      this.comparisonBody.appendChild(tr);
    }
  }
}
