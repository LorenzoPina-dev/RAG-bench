/* Settings · 09 / Configurazione */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  function goldSummary(expected) {
    const entries = Object.entries(expected || {});
    if (!entries.length) return '—';
    return entries
      .map(([subset, counts]) => `${subset}: ${counts && counts.evaluable != null ? counts.evaluable : '—'}/${counts && counts.total != null ? counts.total : '—'}`)
      .join(' · ');
  }

  function preflightHtml(preflight) {
    if (!preflight || preflight.error) {
      return `<div class="preflight-meta">Preflight non disponibile${preflight && preflight.error ? ': ' + dom.esc(preflight.error) : ''}</div>`;
    }
    const phases = preflight.phases || {};
    return `<div class="preflight-strip">
      <div class="preflight-summary">${dom.fmtInt(preflight.total_runnable)} / ${dom.fmtInt(preflight.total_configurations)} configurazioni eseguibili</div>
      <div class="preflight-phases">
        ${Object.entries(phases).map(([phase, info]) => `<span class="preflight-chip">${dom.esc(phase.replace(/_/g, ' '))}: ${dom.esc(info.runnable)}/${dom.esc(info.total)}</span>`).join('')}
      </div>
    </div>`;
  }

  RB.pages.settings = async function renderSettings(root, ctx) {
    const data = await RB.api.getSettings();
    const settings = data.settings || {};
    const models = data.models || [];
    const registry = data.metric_registry || [];
    const splitTable = data.split_table || [];
    const gold = goldSummary(data.expected_gold || settings.expected_sentence_gold_counts || {});
    const projectLabel = (ctx.context && ctx.context.project) || 'Workspace';

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '09 / CONFIGURAZIONE',
        title: 'Settings',
        description: `Impostazioni del progetto ${projectLabel} e registri di valutazione.`,
      })}

      <section class="bench-panel settings-dataset-panel">
        <div class="panel-head">
          <div>
            <h3>Dataset e split</h3>
            <p class="panel-sub">${dom.esc(settings.dataset_id || 'dataset')} · ${dom.esc(settings.revision || 'revision n/d')} · ${dom.esc((settings.subsets || []).join(', ') || 'nessun subset')}</p>
          </div>
          <span class="soft-tag">${(settings.subsets || []).length} SUBSET</span>
        </div>
        <div class="table-wrap">
          <table class="data-table settings-split-table">
            <thead><tr><th>Split</th><th>Valore</th><th>Uso</th><th>Gold attesi</th></tr></thead>
            <tbody>
              ${splitTable.map((row) => `<tr>
                <td><strong>${dom.esc(row.role || '—')}</strong></td>
                <td>${dom.esc(row.split || '—')}</td>
                <td>${dom.esc(row.use || '—')}</td>
                <td>${dom.esc(gold)}</td>
              </tr>`).join('')}
            </tbody>
          </table>
        </div>
        <div class="settings-meta-row">
          <span>seed ${dom.esc(settings.seed != null ? settings.seed : '—')}</span>
          <span>modalità ${dom.esc(settings.mode || '—')}</span>
          <span>embedding ${dom.esc(settings.embedding_model || '—')}</span>
          <span>LLM ${dom.esc(settings.llm || '—')}</span>
        </div>
        ${preflightHtml(data.preflight)}
      </section>

      <div class="settings-grid">
        <section class="bench-panel">
          <div class="panel-head">
            <div>
              <h3>Modelli registrati</h3>
              <p class="panel-sub">Versioni configurate in ${dom.esc(settings.name || 'benchmark')}</p>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-table models-table">
              <thead><tr><th>Ruolo</th><th>Modello</th><th>Versione</th></tr></thead>
              <tbody>
                ${models.map((model, index) => `<tr class="${index === 0 ? 'is-selected' : ''}">
                  <td><strong>${dom.esc(model.role || '—')}</strong></td>
                  <td>${dom.esc(model.model || '—')}</td>
                  <td>${dom.esc(model.version || '—')}</td>
                </tr>`).join('')}
              </tbody>
            </table>
          </div>
          <p class="fine-print">Revision dataset: ${dom.esc(dom.shortId(settings.revision || '', 16))} · ${dom.esc(settings.name || '')}</p>
        </section>

        <section class="bench-panel">
          <div class="panel-head">
            <div>
              <h3>Registro metriche</h3>
              <p class="panel-sub">Definizioni abilitate · non implica dati già calcolati</p>
            </div>
          </div>
          <div class="registry-list">
            ${registry.map((group) => `<div class="registry-row">
              <strong>${dom.esc(group.group || '')}</strong>
              <span>${dom.esc(group.items || '')}</span>
            </div>`).join('')}
          </div>
        </section>
      </div>`;
  };
})();
