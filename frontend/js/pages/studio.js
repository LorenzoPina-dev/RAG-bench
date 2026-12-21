/* Experiment Studio · Configurazione run e parametri dei metodi */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  const EDITABLE_PHASES = ['chunking', 'query_processing', 'retrieval', 'reranking', 'prompting'];

  const state = {
    loadedKey: null,
    subset: '',
    splitRole: 'comparison',
    samples: 0,
    runMode: 'isolated',
    includeIneligibleChunking: true,
    activePhase: 'chunking',
    configsByPhase: {},
    strategyDefaultsByPhase: {},
    launching: false,
    launchMessage: '',
  };

  function cloneRow(row) {
    return {
      configuration_id: row.configuration_id,
      strategy: row.strategy || '',
      configuration: JSON.parse(JSON.stringify(row.configuration || {})),
      runnable: row.runnable !== false,
      enabled: row.runnable !== false,
    };
  }

  function cloneRows(data) {
    const configsByPhase = {};
    const strategyDefaultsByPhase = {};
    for (const phase of data.phases || []) {
      const defaults = {};
      for (const row of data.rows_by_phase[phase] || []) {
        const strategy = row.strategy || '';
        if (!strategy) continue;
        if (!defaults[strategy] || (!defaults[strategy].runnable && row.runnable !== false)) {
          defaults[strategy] = cloneRow(row);
        }
      }
      strategyDefaultsByPhase[phase] = defaults;
      // Exactly one initial configuration per technique.
      configsByPhase[phase] = Object.values(defaults).map((row) => cloneRow(row));
    }
    return { configsByPhase, strategyDefaultsByPhase };
  }

  function ensureInit(data) {
    const key = JSON.stringify(data.settings || {}) + ':' + Object.keys(data.rows_by_phase || {}).length;
    if (state.loadedKey === key) return;
    state.loadedKey = key;
    state.subset = (data.settings && data.settings.subsets && data.settings.subsets[0]) || 'techqa';
    state.splitRole = 'comparison';
    const initial = cloneRows(data);
    state.configsByPhase = initial.configsByPhase;
    state.strategyDefaultsByPhase = initial.strategyDefaultsByPhase;
    state.activePhase = EDITABLE_PHASES.find((p) => (state.configsByPhase[p] || []).length) || 'chunking';
  }

  function phaseLabel(data, phase) {
    return (data.phase_labels && data.phase_labels[phase]) || phase;
  }

  function enabledCount(phase) {
    return (state.configsByPhase[phase] || []).filter((r) => r.enabled).length;
  }

  function phaseStrategies(phase) {
    return Object.keys(state.strategyDefaultsByPhase[phase] || {});
  }

  function cloneConfiguration(row) {
    return {
      configuration_id: null,
      strategy: row.strategy,
      configuration: JSON.parse(JSON.stringify(row.configuration || {})),
      runnable: row.runnable !== false,
      enabled: true,
    };
  }

  function totalIsolatedCount() {
    return EDITABLE_PHASES.reduce((acc, p) => acc + enabledCount(p), 0);
  }

  function totalGridCombinations() {
    const selectedCounts = EDITABLE_PHASES
      .map((phase) => enabledCount(phase))
      .filter((count) => count > 0);
    return selectedCounts.reduce((product, count) => product * count, 1);
  }

  function paramInputHtml(phase, idx, key, value) {
    if (Array.isArray(value)) {
      return `<label class="param-field"><span>${dom.esc(key)}</span><input type="text" class="param-input param-input-wide" data-phase="${dom.attr(phase)}" data-idx="${idx}" data-key="${dom.attr(key)}" data-type="array" value="${dom.attr(JSON.stringify(value))}" readonly title="Lista separatori"></label>`;
    }
    if (key === 'fusion') {
      const opts = ['RRF', 'weighted'].map((o) => `<option value="${o}"${String(value).toLowerCase() === o.toLowerCase() ? ' selected' : ''}>${o}</option>`).join('');
      return `<label class="param-field"><span>${dom.esc(key)}</span><select class="param-input" data-phase="${dom.attr(phase)}" data-idx="${idx}" data-key="${dom.attr(key)}" data-type="string">${opts}</select></label>`;
    }
    if (key === 'templates') {
      const opts = ['basic', 'context_aware', 'json_grounding', 'role_based', 'json_output'].map((o) => `<option value="${o}"${value === o ? ' selected' : ''}>${o}</option>`).join('');
      return `<label class="param-field"><span>${dom.esc(key)}</span><select class="param-input" data-phase="${dom.attr(phase)}" data-idx="${idx}" data-key="${dom.attr(key)}" data-type="string">${opts}</select></label>`;
    }
    const isNum = typeof value === 'number';
    const step = isNum && !Number.isInteger(value) ? '0.05' : '1';
    return `<label class="param-field"><span>${dom.esc(key)}</span><input type="${isNum ? 'number' : 'text'}" step="${step}" class="param-input" data-phase="${dom.attr(phase)}" data-idx="${idx}" data-key="${dom.attr(key)}" data-type="${isNum ? (Number.isInteger(value) ? 'int' : 'float') : 'string'}" value="${dom.attr(value)}"></label>`;
  }

  function render(root, data) {
    ensureInit(data);
    const settings = data.settings || {};
    const expected = settings.expected_gold_counts || {};
    const subsets = settings.subsets || ['techqa', 'cuad'];
    const active = state.activePhase;
    const rows = state.configsByPhase[active] || [];

    root.innerHTML = `
      ${dom.pageHeading({
        title: 'Studio & Parametri',
        description: 'La Grid Search combina tutte le configurazioni abilitate tra le fasi: il conteggio mostra il prodotto teorico dei rami completi. Parti da una configurazione per tecnica, aggiungi varianti con +. Il Test richiede uno snapshot Validation congelato.',
        actions: `<button type="button" class="btn btn-secondary" id="studio-reset">Ripristina default</button>`,
      })}

      <div class="studio-grid">
        <div class="studio-main">
          <section class="bench-panel">
            <div class="studio-controls-bar">
              <div class="control-group">
                <span class="control-label">Dataset</span>
                <div class="subset-chips">
                  ${subsets.map((sub) => {
                    const c = expected[sub];
                    const txt = c ? `${c.evaluable}/${c.total} gold` : '';
                    return `<button type="button" class="subset-chip${state.subset === sub ? ' is-selected' : ''}" data-subset="${dom.attr(sub)}">
                      <span>${dom.esc(sub)}</span>${txt ? `<small>${dom.esc(txt)}</small>` : ''}
                    </button>`;
                  }).join('')}
                </div>
              </div>
              <label class="control-group">
                <span class="control-label">Split</span>
                <select id="studio-split" class="param-input">
                  <option value="comparison"${state.splitRole === 'comparison' ? ' selected' : ''}>Validation</option>
                </select>
              </label>
              <label class="control-group">
                <span class="control-label">Campioni (0 = tutti)</span>
                <input id="studio-samples" type="number" min="0" class="param-input" value="${dom.attr(state.samples)}">
              </label>
              <label class="control-group">
                <span class="control-label">Modalità</span>
                <select id="studio-mode" class="param-input">
                  <option value="isolated"${state.runMode === 'isolated' ? ' selected' : ''}>Grid Search (${totalGridCombinations()} combinazioni · ${totalIsolatedCount()} configurazioni/fase)</option>
                  <option value="baseline"${state.runMode === 'baseline' ? ' selected' : ''}>Baseline unica</option>
                </select>
              </label>
              <label class="control-group studio-grid-toggle" title="Le configurazioni sotto 20 chunk per domanda restano nella grid se producono almeno un chunk per ogni task.">
                <input id="studio-include-ineligible" type="checkbox"${state.includeIneligibleChunking ? ' checked' : ''}${state.runMode === 'baseline' ? ' disabled' : ''}>
                <span class="control-label">Includi chunker sotto 20 chunk/task</span>
              </label>
            </div>
          </section>

          <section class="bench-panel">
            <div class="phase-tabs" role="tablist">
              ${EDITABLE_PHASES.map((phase) => {
                const isAct = phase === active;
                return `<button type="button" role="tab" aria-selected="${isAct}" class="chip-btn${isAct ? ' is-active' : ''}" data-phase-tab="${dom.attr(phase)}">
                  ${dom.esc(phaseLabel(data, phase))} <span class="tab-count">${enabledCount(phase)}</span>
                </button>`;
              }).join('')}
            </div>

            <div class='config-editor-list'>
              ${phaseStrategies(active).map((strategy) => {
                const techniqueRows = rows
                  .map((row, idx) => ({ row, idx }))
                  .filter((item) => item.row.strategy === strategy);
                return `<section class='studio-technique-card'>
                  <div class='studio-technique-head'>
                    <div class='studio-technique-title'>
                      <strong>${dom.esc(strategy)}</strong>
                      <small>${techniqueRows.length} configurazion${techniqueRows.length === 1 ? 'e' : 'i'}</small>
                    </div>
                    <button type='button' class='btn btn-secondary studio-add-config' data-add-configuration='${dom.attr(strategy)}'>
                      ${dom.icon('plus', 'btn-icon')} Aggiungi configurazione
                    </button>
                  </div>
                  <div class='studio-technique-configs'>
                    ${techniqueRows.length ? techniqueRows.map(({ row, idx }, configIndex) => {
                      const entries = Object.entries(row.configuration || {});
                      return `<div class="config-edit-row${row.enabled ? ' is-checked' : ''}">
                        <label class='config-toggle'>
                          <input type='checkbox' data-toggle-phase='${dom.attr(active)}' data-idx='${idx}' ${row.enabled ? 'checked' : ''}>
                          <strong>Configurazione ${configIndex + 1}</strong>
                        </label>
                        <div class='param-fields'>
                          ${entries.length ? entries.map(([k, v]) => paramInputHtml(active, idx, k, v)).join('') : '<span class="muted-cell">Nessun parametro</span>'}
                        </div>
                        <button type='button' class='studio-delete-config' data-delete-configuration='${idx}' aria-label='Elimina configurazione ${configIndex + 1}' title='Elimina configurazione'>
                          ${dom.icon('trash')}
                        </button>
                      </div>`;
                    }).join('') : '<div class="studio-no-config">Nessuna configurazione. Usa “Aggiungi configurazione” per crearne una.</div>'}
                  </div>
                </section>`;
              }).join('') || dom.emptyState('Nessuna tecnica disponibile', 'Nessun metodo configurato per questa fase.')}
            </div>
          </section>
        </div>

        <aside class="studio-aside">
          <div class="bench-panel preview-card">
            <h3 class="preview-title">Riepilogo Run</h3>
            <div class="preview-meta">${dom.esc(state.subset)} · ${dom.esc(state.splitRole === 'confirmation' ? 'Test' : 'Validation')}</div>
            <div class="preview-rows">
              ${EDITABLE_PHASES.map((p) => `<div><span>${dom.esc(phaseLabel(data, p))}</span><strong>${enabledCount(p)} config</strong></div>`).join('')}
              <div><span>Embedding</span><strong>${dom.esc(settings.embedding_model || '—')}</strong></div>
              <div><span>LLM</span><strong>${dom.esc(settings.llm || '—')}</strong></div>
            </div>
            <button type="button" class="btn btn-primary btn-block" id="studio-launch"${state.launching ? ' disabled' : ''}>
              ${state.launching ? 'Avvio in corso…' : 'Avvia Run Live'} ${dom.icon('arrowRight', 'btn-icon')}
            </button>
            ${state.launchMessage ? `<div class="launch-message">${dom.esc(state.launchMessage)}</div>` : ''}
          </div>
        </aside>
      </div>`;

    root.querySelector('#studio-reset').addEventListener('click', () => {
      const initial = cloneRows(data);
      state.configsByPhase = initial.configsByPhase;
      state.strategyDefaultsByPhase = initial.strategyDefaultsByPhase;
      state.launchMessage = 'Parametri ripristinati ai valori di default.';
      render(root, data);
    });
    root.querySelectorAll('[data-subset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.subset = btn.dataset.subset;
        render(root, data);
      });
    });
    root.querySelector('#studio-split').addEventListener('change', (e) => {
      state.splitRole = e.target.value;
      render(root, data);
    });
    root.querySelector('#studio-samples').addEventListener('change', (e) => {
      state.samples = Math.max(0, parseInt(e.target.value || '0', 10) || 0);
    });
    root.querySelector('#studio-mode').addEventListener('change', (e) => {
      state.runMode = e.target.value;
      render(root, data);
    });
    const includeIneligibleToggle = root.querySelector('#studio-include-ineligible');
    if (includeIneligibleToggle) {
      includeIneligibleToggle.addEventListener('change', () => {
        state.includeIneligibleChunking = includeIneligibleToggle.checked;
      });
    }
    root.querySelector('#studio-mode').addEventListener('change', (event) => {
      state.runMode = event.target.value;
      render(root, data);
    });

    root.querySelectorAll('[data-phase-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.activePhase = btn.dataset.phaseTab;
        render(root, data);
      });
    });
    root.querySelectorAll('[data-add-configuration]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const phase = state.activePhase;
        const strategy = btn.dataset.addConfiguration;
        const current = state.configsByPhase[phase] || [];
        const existing = current.filter((row) => row.strategy === strategy);
        const template = existing.length
          ? existing[existing.length - 1]
          : (state.strategyDefaultsByPhase[phase] || {})[strategy];
        if (!template) return;
        current.push(cloneConfiguration(template));
        state.configsByPhase[phase] = current;
        render(root, data);
      });
    });
    root.querySelectorAll('[data-delete-configuration]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const phase = state.activePhase;
        const rows = state.configsByPhase[phase] || [];
        rows.splice(Number(btn.dataset.deleteConfiguration), 1);
        render(root, data);
      });
    });
    root.querySelectorAll('[data-toggle-phase]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const list = state.configsByPhase[cb.dataset.togglePhase] || [];
        const row = list[Number(cb.dataset.idx)];
        if (row) row.enabled = cb.checked;
        render(root, data);
      });
    });
    root.querySelectorAll('.param-input[data-key]').forEach((el) => {
      el.addEventListener('change', () => {
        const list = state.configsByPhase[el.dataset.phase] || [];
        const row = list[Number(el.dataset.idx)];
        if (!row) return;
        const type = el.dataset.type;
        if (type === 'int') row.configuration[el.dataset.key] = parseInt(el.value, 10) || 0;
        else if (type === 'float') row.configuration[el.dataset.key] = parseFloat(el.value) || 0;
        else if (type !== 'array') row.configuration[el.dataset.key] = el.value;
      });
    });

    root.querySelector('#studio-launch').addEventListener('click', async () => {
      state.launching = true;
      state.launchMessage = '';
      render(root, data);
      try {
        const customConfigs = {};
        const phasesToRun = [];
        for (const phase of EDITABLE_PHASES) {
          const enabled = (state.configsByPhase[phase] || []).filter((r) => r.enabled);
          if (!enabled.length) continue;
          phasesToRun.push(phase);
          customConfigs[phase] = (state.runMode === 'baseline' ? [enabled[0]] : enabled).map((r) => ({
            strategy: r.strategy,
            configuration: r.configuration,
          }));
        }
        const res = await RB.api.startRun({
          dataset: state.subset,
          split_role: state.splitRole,
          samples: state.samples,
          phases: phasesToRun,
          custom_configs: customConfigs,
          include_ineligible_chunking: (
            state.runMode === 'isolated' && state.includeIneligibleChunking
          ),
          disable_ragas: true,
        });
        RB.app.setExperiment(res.experiment_id);
        await RB.app.reload();
        dom.toast(`Run avviato: ${res.experiment_id}`);
        dom.navigate('runs');
      } catch (err) {
        state.launchMessage = err.message || 'Errore durante l’avvio.';
      } finally {
        state.launching = false;
        if (dom.parseHash().path === 'studio') render(root, data);
      }
    });
  }

  RB.pages.studio = async function renderStudio(root) {
    const data = await RB.api.getStudio();
    render(root, data);
  };
})();
