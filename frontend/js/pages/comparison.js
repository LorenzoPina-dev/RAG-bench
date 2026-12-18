/* Analisi comparativa · 06 / Attribuzione della qualità */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  function bestRow(rows, metric) {
    if (!rows || !rows.length) return null;
    const key = metric === 'ndcg' ? 'ndcg' : 'recall';
    return [...rows].sort((a, b) => Number(b[key]) - Number(a[key]))[0];
  }

  RB.pages.comparison = async function renderComparison(root, ctx) {
    const [settingsData, validation, overview] = await Promise.all([
      RB.api.getSettings(),
      RB.api.getValidation(ctx.experiment, 'recall'),
      RB.api.getOverview(ctx.experiment),
    ]);
    const settings = settingsData.settings || {};
    const metrics = settingsData.metric_registry || [];
    const rows = validation.rows || [];
    const best = bestRow(rows, 'recall');
    const metadata = overview.metadata || {};
    const splitLabel = metadata.split_label || 'Validation';
    const reference = best ? dom.compactConfig(best.retrieval_configuration_id || best.retriever || '') : null;
    const referenceValue = best ? dom.fmtNum(best.recall, 3) : null;
    const metricName = 'Recall@10';
    const primaryMetric = 'Recall@10';

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '06 / ATTRIBUZIONE DELLA QUALITÀ',
        title: 'Analisi comparativa',
        description: 'Misura il contributo di ogni scelta tecnica alla qualità della risposta, a parità di query.',
        actions: `<button type="button" class="btn btn-secondary" id="comparison-open-validation">Apri Validation Lab ${dom.icon('arrowRight', 'btn-arrow')}</button>`,
      })}

      <div class="toolbar-chips">
        <span class="info-chip">Split: ${dom.esc(splitLabel)}</span>
        <span class="info-chip">Riferimento: ${dom.esc(reference || '—')}</span>
        <span class="info-chip">Metrica: ${dom.esc(metricName)}</span>
        <span class="toolbar-meta">${rows.length} configurazioni persistite · ${best && best.query_count != null ? dom.fmtInt(best.query_count) : '—'} query per configurazione</span>
      </div>

      <div class="comparison-kpis">
        <div class="bench-kpi-card overview-kpi">
          <div class="bench-kpi-label">${dom.esc(primaryMetric)} · riferimento</div>
          <div class="bench-kpi-value">${referenceValue != null ? dom.esc(referenceValue) : '—'}</div>
          <div class="bench-kpi-foot">${dom.esc(best ? `${reference} · ${best.chunker || ''} / ${best.retriever || ''}` : 'Nessuna configurazione selezionata')}</div>
        </div>
        <div class="bench-kpi-card overview-kpi">
          <div class="bench-kpi-label">Contributo maggiore</div>
          <div class="bench-kpi-value">—</div>
          <div class="bench-kpi-foot">Richiede esperimenti di ablation con risposte persistite</div>
        </div>
        <div class="bench-kpi-card overview-kpi">
          <div class="bench-kpi-label">Query valutate · riferimento</div>
          <div class="bench-kpi-value">${best && best.query_count != null ? dom.esc(dom.fmtInt(best.query_count)) + ' query' : '—'}</div>
          <div class="bench-kpi-foot">Stessa finestra di query per Recall@10 e nDCG@10</div>
        </div>
      </div>

      <div class="comparison-middle-grid">
        <section class="bench-panel">
          <div class="panel-head">
            <div>
              <h3>Contributo per componente</h3>
              <p class="panel-sub">Qualità persa sostituendo una sola scelta (riferimento − variante).</p>
            </div>
          </div>
          ${dom.emptyState(
            'Nessuna attribuzione persistita',
            'Lo snapshot contiene metriche retrieval, ma non coppie di ablation con qualità della risposta (Faithfulness / citation correctness) da attribuire ai componenti.',
            `<button type="button" class="btn btn-secondary" id="comparison-open-studio">Apri Experiment Studio</button>`
          )}
        </section>
        <section class="bench-panel">
          <div class="panel-head">
            <div>
              <h3>Sensibilità dei parametri</h3>
              <p class="panel-sub">Griglia parametro × metrica su Validation.</p>
            </div>
          </div>
          ${dom.emptyState('Sensibilità non disponibile', 'Servono più configurazioni con la stessa metrica di risposta per costruire la griglia di sensibilità.')}
        </section>
      </div>

      <section class="bench-panel">
        <div class="panel-head">
          <div>
            <h3>Ranking delle ablation</h3>
            <p class="panel-sub">Stesse query e stesso contesto sperimentale. I delta non sono additivi.</p>
          </div>
          <span class="soft-tag">${metrics.length} GRUPPI METRICI</span>
        </div>
        <div class="table-wrap">
          <table class="data-table comparison-table">
            <thead><tr><th>#</th><th>Componente</th><th>Configurazione di riferimento</th><th>Variante controllata</th><th>Metrica variante</th><th>Contributo</th></tr></thead>
            <tbody>
              ${rows.map((row, index) => `<tr>
                <td>${String(index + 1).padStart(2, '0')}</td>
                <td>${dom.esc((row.chunker || 'Retrieval') + ' × ' + (row.retriever || ''))}</td>
                <td>${dom.esc(dom.compactConfig(row.chunking_configuration_id || '') + ' / ' + dom.compactConfig(row.retrieval_configuration_id || ''))}</td>
                <td class="muted-cell">Ablation non eseguita</td>
                <td>${dom.fmtNum(row.recall, 3)} recall · ${dom.fmtNum(row.ndcg, 3)} nDCG</td>
                <td class="muted-cell">—</td>
              </tr>`).join('')}
            </tbody>
          </table>
        </div>
        ${rows.length ? `<p class="fine-print">Righe informative: mostrano le configurazioni retrieval realmente persistite; il contributo causale richiede la variante controllata.</p>` : '<div class="chart-empty">Nessuna configurazione persistita.</div>'}
      </section>`;

    root.querySelector('#comparison-open-validation').addEventListener('click', () => dom.navigate('validation'));
    const studioBtn = root.querySelector('#comparison-open-studio');
    if (studioBtn) studioBtn.addEventListener('click', () => dom.navigate('studio'));
  };
})();
