/* Test Results · 04 / Generalizzazione */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  function pickComparisonValue(comparison, keys) {
    if (!comparison) return null;
    for (const key of keys) {
      if (comparison[key] != null) return comparison[key];
    }
    return null;
  }

  function leaderboardHtml(data) {
    const comparisons = data.comparisons || [];
    if (!comparisons.length) {
      return dom.emptyState(
        'Nessuna configurazione congelata',
        'Non risultano ancora run di conferma con confronto Validation→Test nello store. Blocca una configurazione validata da Validation Lab.',
        `<button type="button" class="btn btn-primary" id="test-empty-validation">Apri Validation Lab</button>`
      );
    }
    return `<div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>#</th><th>Config. / famiglia</th><th>Retriever</th><th>Valid.</th><th>Test</th><th>Delta</th></tr></thead>
        <tbody>
          ${comparisons.map((row, index) => {
            const config = pickComparisonValue(row, ['configuration_id', 'retrieval_configuration_id', 'experiment_id']) || '—';
            const chunker = pickComparisonValue(row, ['chunker', 'chunking_strategy']) || '—';
            const retriever = pickComparisonValue(row, ['retriever', 'retrieval_strategy']) || '—';
            const valid = pickComparisonValue(row, ['validation_recall', 'validation_score', 'validation_value']);
            const test = pickComparisonValue(row, ['test_recall', 'confirmation_score', 'test_value']);
            const delta = pickComparisonValue(row, ['delta', 'validation_test_delta', 'difference']);
            return `<tr>
              <td>${String(index + 1).padStart(2, '0')}</td>
              <td><strong>${dom.esc(dom.compactConfig(config))}</strong> · ${dom.esc(chunker)}</td>
              <td>${dom.esc(retriever)}</td>
              <td>${valid != null ? dom.fmtMetric(valid) : '—'}</td>
              <td>${test != null ? dom.fmtMetric(test) : '—'}</td>
              <td>${delta != null ? dom.fmtMetric(delta) : '—'}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    </div>`;
  }

  function runsHtml(runs) {
    if (!runs.length) {
      return dom.emptyState(
        'Nessuna run di conferma',
        'Lo snapshot non contiene esperimenti con split_role confirmation. Le pipeline finaliste compariranno qui dopo il freeze su Validation.'
      );
    }
    return `<div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>Esperimento</th><th>Stato</th><th>Fasi completate</th><th>Artefatti</th><th>Avviato</th></tr></thead>
        <tbody>
          ${runs.map((run) => `<tr>
            <td><strong>${dom.esc(dom.shortId(run.experiment_id, 12))}</strong></td>
            <td>${dom.statusBadge(dom.statusClass(run.status), dom.statusLabel(run.status))}</td>
            <td>${run.completed_phases ? dom.esc(Array.isArray(run.completed_phases) ? run.completed_phases.join(', ') : run.completed_phases) : '—'}</td>
            <td>${run.artifact_count != null ? dom.fmtInt(run.artifact_count) : '—'}</td>
            <td>${dom.esc(dom.fmtDate(run.created_at || run.started_at || ''))}</td>
          </tr>`).join('')}
        </tbody>
      </table>
    </div>`;
  }

  RB.pages['test-results'] = async function renderTestResults(root, ctx) {
    const [data, settings] = await Promise.all([
      RB.api.getTestResults(),
      RB.api.getSettings().catch(() => ({})),
    ]);
    const runs = data.runs || [];
    const comparisons = data.comparisons || [];
    const bestTest = comparisons.length
      ? Math.max(...comparisons.map((row) => Number(pickComparisonValue(row, ['test_recall', 'confirmation_score', 'test_value']) || 0)))
      : null;
    const bestValidation = comparisons.length
      ? Math.max(...comparisons.map((row) => Number(pickComparisonValue(row, ['validation_recall', 'validation_score', 'validation_value']) || 0)))
      : null;
    const delta = bestTest != null && bestValidation != null ? bestTest - bestValidation : null;
    const settingsInfo = (settings.settings || {});
    const splitLabels = Object.entries(settingsInfo.split_roles || {})
      .map(([role, split]) => `${role}: ${split}`)
      .join(' · ');

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '04 / GENERALIZZAZIONE',
        title: 'Test Results',
        description: 'Confronta configurazioni congelate su query mai viste.',
        actions: `<button type="button" class="btn btn-secondary" id="test-open-validation">Apri validazione ${dom.icon('arrowRight', 'btn-arrow')}</button>`,
      })}

      <div class="bench-kpi-grid overview-kpis">
        <div class="bench-kpi-card overview-kpi">
          <div class="bench-kpi-label">Configurazioni congelate</div>
          <div class="bench-kpi-value">${dom.fmtInt(data.n_frozen != null ? data.n_frozen : runs.length)}</div>
          <div class="bench-kpi-foot">Run di conferma con selection congelata</div>
        </div>
        <div class="bench-kpi-card overview-kpi">
          <div class="bench-kpi-label">Migliore Recall@10 · Test</div>
          <div class="bench-kpi-value">${bestTest != null ? dom.fmtMetric(bestTest) : '—'}</div>
          <div class="bench-kpi-foot">${comparisons.length ? `${comparisons.length} confronti disponibili` : 'Nessun confronto persistito'}</div>
        </div>
        <div class="bench-kpi-card overview-kpi">
          <div class="bench-kpi-label">Validation → Test</div>
          <div class="bench-kpi-value">${delta != null ? (delta >= 0 ? '+' : '') + dom.fmtMetric(delta) : '—'}</div>
          <div class="bench-kpi-foot">Delta evidenziato dal confronto reale</div>
        </div>
        <div class="bench-kpi-card overview-kpi">
          <div class="bench-kpi-label">Artefatti Test</div>
          <div class="bench-kpi-value">${dom.fmtInt(data.n_artifacts || 0)}</div>
          <div class="bench-kpi-foot">Output prodotti dalle run di conferma</div>
        </div>
      </div>

      <section class="bench-panel">
        <div class="panel-head">
          <div>
            <h3>Leaderboard</h3>
            <p class="panel-sub">Metrica primaria del confronto Validation / Test · split roles: ${dom.esc(splitLabels || 'n/d')}</p>
          </div>
          <span class="soft-tag">${comparisons.length} CONFIG. CONGELATE</span>
        </div>
        ${leaderboardHtml(data)}
      </section>

      <section class="bench-panel">
        <div class="panel-head">
          <div>
            <h3>Pipeline finaliste · configurazioni complete</h3>
            <p class="panel-sub">${runs.length ? 'Run di conferma registrate nello store' : 'Nessuna run di conferma registrata nello store'}</p>
          </div>
          <span class="soft-tag">${runs.length} RUN TEST</span>
        </div>
        ${runsHtml(runs)}
      </section>

      <div class="test-bottom-grid">
        <section class="bench-panel chart-panel">
          <div class="panel-head">
            <div>
              <h3>Matrice chunker × retriever</h3>
              <p class="panel-sub">Recall@10 · solo combinazioni congelate e valutate</p>
            </div>
          </div>
          ${comparisons.length
            ? '<div class="chart-empty">La matrice è disponibile quando lo store contiene più righe congelate.</div>'
            : dom.emptyState('Matrice non disponibile', 'Servono run di conferma con configurazioni congelate per popolare la matrice Test.')}
        </section>
        <section class="bench-panel protocol-panel">
          <div class="panel-head">
            <div>
              <h3>Protocollo test</h3>
              <p class="panel-sub">Definizione del perimetro di valutazione</p>
            </div>
            <span class="soft-tag">SPLIT TEST ISOLATO</span>
          </div>
          <p class="protocol-copy">Le celle vuote indicano combinazioni non valutate sul Test. Il delta è calcolato sulla stessa configurazione, senza riottimizzare parametri.</p>
          <p class="protocol-copy">${dom.esc(splitLabels || 'Split role: exploration, comparison, confirmation')}</p>
          <button type="button" class="btn btn-secondary" id="test-open-runs">Apri i run ${dom.icon('arrowRight', 'btn-arrow')}</button>
        </section>
      </div>`;

    root.querySelector('#test-open-validation').addEventListener('click', () => dom.navigate('validation'));
    const emptyValidation = root.querySelector('#test-empty-validation');
    if (emptyValidation) emptyValidation.addEventListener('click', () => dom.navigate('validation'));
    root.querySelector('#test-open-runs').addEventListener('click', () => dom.navigate('runs'));
  };
})();
