/* Live Phase Results · risultati intermedi della pipeline */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;
  const PHASES = [
    ['chunking', 'Chunking'],
    ['embedding', 'Embedding'],
    ['query_processing', 'Query processing'],
    ['retrieval', 'Retrieval'],
    ['reranking', 'Reranking'],
    ['prompting', 'Generazione'],
  ];
  const view = { phase: 'chunking', metricByPhase: {}, pollTimer: null };

  function stopPolling() {
    if (view.pollTimer) {
      clearTimeout(view.pollTimer);
      view.pollTimer = null;
    }
  }

  function phaseRows(analytics, phase) {
    if (phase === 'chunking') return analytics.chunking || [];
    return (analytics.phases || []).filter((row) => row.phase === phase);
  }

  function phaseStatus(rows) {
    if (!rows.length) return 'pending';
    if (rows.some((row) => row.status === 'running')) return 'running';
    if (rows.some((row) => row.status === 'failed')) return 'failed';
    if (rows.some((row) => row.status === 'completed')) return 'completed';
    if (rows.every((row) => row.status === 'skipped')) return 'skipped';
    return 'pending';
  }

  function phaseStatusLabel(status) {
    return {
      completed: 'Completata',
      running: 'In corso',
      failed: 'Con errori',
      skipped: 'Saltata',
      pending: 'In attesa',
    }[status] || status;
  }

  function phaseTab(phase, label, rows) {
    const status = phaseStatus(rows);
    const cls = dom.statusClass(status);
    const selected = view.phase === phase;
    return `<button type="button" class="phase-results-tab${selected ? ' is-active' : ''} phase-results-tab-${cls}" data-phase="${phase}" aria-pressed="${selected}">
      <span class="phase-results-tab-label">${dom.esc(label)}</span>
      <span class="phase-results-tab-status">${dom.statusIcon(cls)} ${dom.esc(phaseStatusLabel(status))}</span>
      <span class="phase-results-tab-count">${rows.length} config.</span>
    </button>`;
  }

  function formatTime(row) {
    const value = row.chunking_elapsed_s != null
      ? row.chunking_elapsed_s
      : row.execution_time_total_s != null
        ? row.execution_time_total_s
        : row.execution_time_mean_s;
    return value == null ? '—' : `${dom.fmtNum(value, 2)} s`;
  }

  function metricValue(row) {
    const byAnnotator = Object.entries(row.primary_metric_by_annotator || {})
      .filter(([, item]) => item && item.value != null)
      .sort(([left], [right]) => left.localeCompare(right));
    const values = [];
    if (row.primary_metric != null) {
      values.push(`Comune: ${dom.fmtNum(row.primary_metric, 4)} (n=${dom.fmtInt(row.primary_metric_task_count || 0)})`);
    }
    byAnnotator.forEach(([annotator, item]) => {
      values.push(`${annotator}: ${dom.fmtNum(item.value, 4)} (n=${dom.fmtInt(item.count || 0)})`);
    });
    return values.length ? values.join(' · ') : '—';
  }

  function embeddingMetricDetails(row) {
    const metrics = Object.entries(row.metrics_summary || {})
      .filter(([, summary]) => summary && Number(summary.count || 0) > 0 && summary.mean != null)
      .sort(([left], [right]) => left.localeCompare(right));
    if (!metrics.length) return '';
    return `<details class="phase-embedding-metrics">
      <summary>Metriche complete (${metrics.length})</summary>
      <div class="table-wrap">
        <table class="data-table phase-embedding-metric-table">
          <thead><tr><th>Metrica</th><th>Media</th><th>Mediana</th><th>Dev. std</th><th>Min</th><th>Max</th><th>Copertura</th></tr></thead>
          <tbody>${metrics.map(([key, summary]) => `<tr>
            <td>${dom.esc(summary.label || key)}</td>
            <td>${dom.esc(dom.fmtNum(summary.mean, 5))}</td>
            <td>${dom.esc(dom.fmtNum(summary.median, 5))}</td>
            <td>${dom.esc(dom.fmtNum(summary.std, 5))}</td>
            <td>${dom.esc(dom.fmtNum(summary.min, 5))}</td>
            <td>${dom.esc(dom.fmtNum(summary.max, 5))}</td>
            <td>${dom.esc(dom.fmtInt(summary.count || 0))}/${dom.esc(dom.fmtInt(summary.total || 0))}</td>
          </tr>`).join('')}</tbody>
        </table>
      </div>
    </details>`;
  }

  function tableHtml(rows, phase) {
    if (!rows.length) {
      return dom.emptyState(
        'Nessun risultato di fase disponibile',
        'La tabella si popolerà quando la fase salverà i propri artefatti metrici. Una configurazione ancora in esecuzione non viene trattata come un risultato.',
      );
    }
    const label = phase === 'chunking'
      ? 'Gold Span Integrity · singolo chunk'
      : (rows.find((row) => row.primary_metric_label) || {}).primary_metric_label || 'Metrica primaria';

    const renderRow = (row) => {
      const status = dom.statusClass(row.status);
      const taskCount = row.task_count == null ? '—' : dom.fmtInt(row.task_count);
      const totalChunks = row.total_chunks == null ? '' : ` · ${dom.fmtInt(row.total_chunks)} chunk`;
      const queryDiagnostics = row.query_processing_diagnostics || {};
      const queryDiagnosticText = [
        queryDiagnostics.summary,
        queryDiagnostics.error_summary,
      ].filter(Boolean).join(' · ');
      const issue = [
        queryDiagnosticText,
        row.metrics_diagnostic,
        row.skip_reason,
        row.status === 'failed' ? 'Verificare il dettaglio del nodo nel Lineage.' : '',
        shardFailed ? `${dom.fmtInt(shardFailed)} task-shard falliti` : '',
      ].filter(Boolean).join(' · ');
      const displayLabel = phase === 'embedding'
        ? (row.upstream_chunker_label || 'Chunker non identificato')
        : (row.label || row.configuration_id || '—');
      const detailLabel = phase === 'embedding'
        ? `Embedding · ${row.label || row.configuration_id || '—'}`
        : row.configuration_id || '';
      const ids = phase === 'embedding'
        ? `Chunker: ${row.upstream_chunker_configuration_id || row.branch || '—'} · Embedding: ${row.configuration_id || '—'}`
        : `${row.configuration_id || ''}${row.branch && row.branch !== 'root' ? ' · ' + row.branch : ''}`;
      const executionLabel = row.execution_mode === 'cohort_batch'
        ? 'Batch sull’intera coorte'
        : row.execution_mode === 'question_task_shards'
          ? 'Esecuzione separata per domanda'
          : 'Protocollo legacy / non specificato';
      const shardTotal = Number(row.task_shard_total || 0);
      const shardCompleted = Number(row.task_shard_completed || 0);
      const shardFailed = Number(row.task_shard_failed || 0);
      const shardLabel = shardTotal
        ? `Shard domanda: ${dom.fmtInt(shardCompleted)}/${dom.fmtInt(shardTotal)} completati${shardFailed ? ` · ${dom.fmtInt(shardFailed)} falliti` : ''}`
        : executionLabel;
      const mainRow = `<tr>
        <td><strong>${dom.esc(displayLabel)}</strong><small class="row-sub">${dom.esc(detailLabel)}</small><small class="row-sub">${dom.esc(ids)}</small><small class="row-sub">${dom.esc(shardLabel)}</small></td>
        <td>${dom.statusBadge(status, phaseStatusLabel(row.status || 'pending'))}</td>
        <td>${taskCount}${dom.esc(totalChunks)}</td>
        <td><strong>${dom.esc(metricValue(row))}</strong></td>
        <td>${dom.esc(formatTime(row))}</td>
        <td class="phase-results-issue">${issue ? dom.esc(issue) : '—'}</td>
      </tr>`;
      if (phase !== 'embedding') return mainRow;
      const details = embeddingMetricDetails(row);
      return mainRow + (details
        ? `<tr class="phase-embedding-details-row"><td colspan="6">${details}</td></tr>`
        : '');
    };

    let body;
    if (phase === 'embedding') {
      const groups = new Map();
      rows.forEach((row) => {
        const strategy = String(row.upstream_chunker_strategy || 'unknown');
        if (!groups.has(strategy)) groups.set(strategy, []);
        groups.get(strategy).push(row);
      });
      body = [...groups.entries()]
        .sort(([left], [right]) => left.localeCompare(right))
        .map(([strategy, groupRows]) => `
          <tr class="phase-results-group-row">
            <td colspan="6">
              <strong>Chunker: ${dom.esc(strategy)}</strong>
              <small>${groupRows.length} ramo/i · metriche aggregate separatamente per configurazione a monte</small>
            </td>
          </tr>
          ${groupRows
            .sort((left, right) => String(left.upstream_chunker_label || '').localeCompare(String(right.upstream_chunker_label || '')))
            .map(renderRow).join('')}
        `).join('');
    } else {
      body = rows.map(renderRow).join('');
    }

    return `<div class="table-wrap">
      <table class="data-table phase-results-table">
        <thead><tr><th>${phase === 'embedding' ? 'Chunker / configurazione embedding' : 'Configurazione'}</th><th>Stato</th><th>Task con metriche</th><th>${dom.esc(label)}</th><th>Tempo</th><th>Diagnostica</th></tr></thead>
        <tbody>${body}</tbody>
      </table>
    </div>`;
  }

  function embeddingCoverageHtml(coverage) {
    if (!coverage || !Number(coverage.expected || 0)) return '';
    const expected = Number(coverage.expected || 0);
    const embedded = Number(coverage.embedded || 0);
    const missing = coverage.missing || [];
    const missingText = missing.length
      ? missing.map((item) => {
          const label = item.label || item.strategy || item.configuration_id;
          const status = item.embedding_status || 'not_created';
          const reason = item.failure_reason
            ? ` — ${item.failure_type ? item.failure_type + ': ' : ''}${item.failure_reason}`
            : status === 'not_created'
              ? ' — branch embedding non creato'
              : '';
          const phase = item.failed_phase ? ` (fase: ${item.failed_phase})` : '';
          return `${label}: ${status}${phase}${reason}`;
        }).join(' · ')
      : 'Tutti i chunker completati e utilizzabili hanno un branch embedding.';
    return `<section class="bench-panel phase-embedding-coverage${missing.length ? ' is-warning' : ''}">
      <div><strong>Copertura embedding per chunker: ${embedded}/${expected}</strong>
      <p>${dom.esc(missingText)}</p></div>
    </section>`;
  }

  function metricOptions(rows) {
    const metrics = new Map();
    rows.forEach((row) => {
      Object.entries(row.metrics_summary || {}).forEach(([key, summary]) => {
        if (summary && summary.count > 0) metrics.set(key, summary.label || key);
      });
    });
    return [...metrics.entries()];
  }

  function chooseMetric(rows, phase) {
    const options = metricOptions(rows);
    const preferred = {
      embedding: 'invalid_vector_rate',
      query_processing: 'transform_success',
      prompting: 'token_f1',
    }[phase] || (
      phase === 'chunking'
        ? ((options.find(([key]) => key.startsWith('gold_span_integrity_single_chunk')) || [null])[0])
        : ['retrieval', 'reranking'].includes(phase)
          ? ((
              options.find(([key]) => key.startsWith('sentence_ndcg__annotator__'))
              || options.find(([key]) => key === 'sentence_ndcg')
              || [null]
            )[0])
          : null
    );
    let selected = view.metricByPhase[phase];
    if (!options.some(([key]) => key === selected)) {
      selected = options.some(([key]) => key === preferred) ? preferred : (options[0] || [null])[0];
      view.metricByPhase[phase] = selected;
    }
    return { options, selected };
  }

  function kpi(label, value, note) {
    return `<div class="bench-kpi-card overview-kpi">
      <div class="bench-kpi-label">${dom.esc(label)}</div>
      <div class="bench-kpi-value">${dom.esc(String(value))}</div>
      <div class="bench-kpi-foot">${dom.esc(note || '')}</div>
    </div>`;
  }

  function renderChunkingCharts(rows) {
    RB.charts.phaseRanking(document.getElementById('phase-chart-primary'), rows);
    RB.charts.chunkingPreservation(document.getElementById('phase-chart-preservation'), rows);
    RB.charts.chunkingFragmentation(document.getElementById('phase-chart-fragmentation'), rows);
    RB.charts.chunkingStructure(document.getElementById('phase-chart-structure'), rows);
    RB.charts.chunkingRedundancy(document.getElementById('phase-chart-redundancy'), rows);
    RB.charts.phaseRuntime(document.getElementById('phase-chart-runtime'), rows, 'chunking');
  }

  function renderGenericCharts(rows, phase, metric) {
    RB.charts.phaseRanking(document.getElementById('phase-chart-primary'), rows);
    RB.charts.phaseMetric(document.getElementById('phase-chart-metric'), rows, metric);
    RB.charts.phaseDistribution(document.getElementById('phase-chart-distribution'), rows, metric);
    RB.charts.phaseRuntime(document.getElementById('phase-chart-runtime'), rows, phase);
  }

  function renderResults(root, ctx, data) {
    if (RB.charts && RB.charts.purgeRoot) RB.charts.purgeRoot(root);
    const analytics = data.live_results || {};
    const metadata = data.metadata || {};
    const experimentId = data.experiment_id || ctx.experiment || '';
    const selectedPhase = view.phase;
    const rows = phaseRows(analytics, selectedPhase);
    const counts = {
      completed: rows.filter((row) => row.status === 'completed').length,
      running: rows.filter((row) => row.status === 'running').length,
      failed: rows.filter((row) => row.status === 'failed').length,
      skipped: rows.filter((row) => row.status === 'skipped').length,
    };
    const taskCount = rows.reduce((sum, row) => sum + Number(row.task_count || 0), 0);
    const active = ['running', 'created'].includes(String(metadata.status || '').toLowerCase());
    const freshness = analytics.generated_at ? dom.fmtTime(analytics.generated_at) : '—';
    const currentLabel = (PHASES.find(([phase]) => phase === selectedPhase) || [selectedPhase, selectedPhase])[1];
    const chunking = selectedPhase === 'chunking';
    const metricSelection = chooseMetric(rows, selectedPhase);
    const metricControls = metricSelection && metricSelection.options.length
      ? `<label class="phase-results-metric-select"><span>Metrica</span><select id="phase-results-metric">${metricSelection.options.map(([key, label]) => `<option value="${dom.attr(key)}"${key === metricSelection.selected ? ' selected' : ''}>${dom.esc(label)}</option>`).join('')}</select></label>`
      : '';
    const chartMarkup = chunking
      ? `<div class="phase-results-chart-grid">
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Ranking · preservazione gold</h3><p class="panel-sub">Metrica primaria; grigio = configurazione non idonea.</p></div></div><div id="phase-chart-primary" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Copertura e integrità</h3><p class="panel-sub">Le metriche sono confrontate separatamente per il modello che ha generato la risposta; il gold non viene fuso.</p></div></div><div id="phase-chart-preservation" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Frammentazione e confini</h3><p class="panel-sub">Frammentazione, tagli sui confini e duplicazione per modello generatore.</p></div></div><div id="phase-chart-fragmentation" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Struttura dei chunk</h3><p class="panel-sub">Numero medio di chunk per task e lunghezza media in token, su assi distinti.</p></div></div><div id="phase-chart-structure" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Ridondanza e duplicazione</h3><p class="panel-sub">Duplicazione nel testo sorgente e nelle evidenze gold, mantenendo separate le annotazioni.</p></div></div><div id="phase-chart-redundancy" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Tempo di esecuzione</h3><p class="panel-sub">Tempo registrato per configurazione; non è una stima.</p></div></div><div id="phase-chart-runtime" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Metriche gold per modello risposta</h3><p class="panel-sub">Ogni serie usa il gold associato alle risposte generate da GPT o Claude; i task con un solo generatore restano nella serie comune.</p></div>${metricControls}</div><div id="phase-chart-metric" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Distribuzione per task e modello risposta</h3><p class="panel-sub">La distribuzione mantiene separati i task e i modelli che hanno generato le risposte.</p></div></div><div id="phase-chart-distribution" class="phase-results-chart"></div></section>
        </div>`
      : `<div class="phase-results-chart-grid">
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Metrica primaria per configurazione</h3><p class="panel-sub">Confronto della metrica dichiarata nel protocollo della fase.</p></div></div><div id="phase-chart-primary" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Confronto diagnostico</h3><p class="panel-sub">Media per configurazione e deviazione standard tra task.</p></div>${metricControls}</div><div id="phase-chart-metric" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Distribuzione per task</h3><p class="panel-sub">Box plot: rende visibili variabilità e casi anomali che la media nasconde.</p></div></div><div id="phase-chart-distribution" class="phase-results-chart"></div></section>
          <section class="bench-panel phase-results-chart-panel"><div class="panel-head"><div><h3>Tempo di esecuzione</h3><p class="panel-sub">Tempo totale o medio registrato, in base all’artefatto disponibile.</p></div></div><div id="phase-chart-runtime" class="phase-results-chart"></div></section>
        </div>`;

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: 'RISULTATI / MONITORAGGIO INCREMENTALE',
        title: 'Risultati per fase',
        description: 'Consulta i risultati intermedi appena gli artefatti di ciascuna fase vengono salvati. Le fasi non ancora concluse restano esplicitamente in attesa.',
        actions: `<button type="button" class="btn btn-secondary" id="phase-results-refresh">${dom.icon('refresh', 'btn-icon')} Aggiorna</button>`,
      })}
      <div class="toolbar-chips">
        <span class="info-chip is-strong">${dom.esc(experimentId)}</span>
        <span class="info-chip">${dom.esc(metadata.split_label || metadata.split_role || 'Split non specificato')}</span>
        <span class="info-chip">${active ? 'Aggiornamento automatico · 5 s' : 'Snapshot persistito'}</span>
        <span class="toolbar-meta">Dati letti: ${dom.esc(freshness)}</span>
      </div>
      ${analytics.analytics_error ? `<section class="bench-panel phase-results-warning"><strong>Analytics non disponibili</strong><p>${dom.esc(analytics.analytics_error)}</p></section>` : ''}
      ${selectedPhase === 'embedding' ? embeddingCoverageHtml(analytics.embedding_chunker_coverage) : ''}
      <section class="phase-results-tabs" aria-label="Seleziona fase">
        ${PHASES.map(([phase, label]) => phaseTab(phase, label, phaseRows(analytics, phase))).join('')}
      </section>
      <section class="bench-panel phase-results-summary">
        <div class="panel-head">
          <div><h3>${dom.esc(currentLabel)}</h3><p class="panel-sub">Stato: ${dom.esc(phaseStatusLabel(phaseStatus(rows)))} · ${rows.length} configurazioni registrate</p></div>
          <span class="soft-tag">${rows.length ? 'Artefatti disponibili' : 'In attesa degli artefatti'}</span>
        </div>
        <div class="phase-results-kpis">
          ${kpi('Configurazioni completate', counts.completed, `${rows.length} totali`)}
          ${kpi('In esecuzione', counts.running, 'Non conteggiate come risultati conclusi')}
          ${kpi('Errori / saltate', counts.failed + counts.skipped, `${counts.failed} errori · ${counts.skipped} saltate`)}
          ${kpi('Task con metriche', dom.fmtInt(taskCount), 'Somma sulle configurazioni mostrate')}
        </div>
      </section>
      ${rows.length ? chartMarkup : `<section class="bench-panel phase-results-empty">${dom.emptyState(
        'Risultati non ancora pubblicati per questa fase',
        'Quando la fase completa una configurazione e persiste i relativi artefatti Parquet, i grafici appariranno qui. Controlla Avanzamento e Lineage per distinguere una fase ancora in corso da un errore.',
        '<button type="button" class="btn btn-secondary" id="phase-results-open-runs">Apri Avanzamento</button>'
      )}</section>`}
      <section class="bench-panel phase-results-table-panel">
        <div class="panel-head"><div><h3>Dettaglio configurazioni</h3><p class="panel-sub">Lo stato della singola configurazione è separato dalla disponibilità delle sue metriche.</p></div></div>
        ${tableHtml(rows, selectedPhase)}
      </section>`;

    root.querySelectorAll('[data-phase]').forEach((button) => {
      button.addEventListener('click', () => {
        view.phase = button.dataset.phase;
        renderResults(root, ctx, data);
      });
    });
    const refresh = root.querySelector('#phase-results-refresh');
    if (refresh) refresh.addEventListener('click', async () => {
      refresh.disabled = true;
      try {
        const fresh = await RB.api.getOverview(ctx.experiment);
        renderResults(root, ctx, fresh);
      } catch (error) {
        dom.toast('Aggiornamento risultati non riuscito: ' + (error.message || String(error)), 'danger');
      } finally {
        const current = root.querySelector('#phase-results-refresh');
        if (current) current.disabled = false;
      }
    });
    const openRuns = root.querySelector('#phase-results-open-runs');
    if (openRuns) openRuns.addEventListener('click', () => dom.navigate('runs'));

    if (chunking && rows.length) renderChunkingCharts(rows);
    if (rows.length && metricSelection && metricSelection.selected) {
      if (!chunking) renderGenericCharts(rows, selectedPhase, metricSelection.selected);
      else {
        RB.charts.phaseMetric(document.getElementById('phase-chart-metric'), rows, metricSelection.selected);
        RB.charts.phaseDistribution(document.getElementById('phase-chart-distribution'), rows, metricSelection.selected);
      }
      const select = root.querySelector('#phase-results-metric');
      if (select) select.addEventListener('change', () => {
        view.metricByPhase[selectedPhase] = select.value;
        RB.charts.phaseMetric(document.getElementById('phase-chart-metric'), rows, select.value);
        RB.charts.phaseDistribution(document.getElementById('phase-chart-distribution'), rows, select.value);
      });
    }
    schedulePolling(root, ctx, data);
  }

  function schedulePolling(root, ctx, data) {
    stopPolling();
    const status = String((data.metadata || {}).status || '').toLowerCase();
    if (!['running', 'created'].includes(status)) return;
    view.pollTimer = setTimeout(async () => {
      if (dom.parseHash().path !== 'phase-results') return;
      try {
        const fresh = await RB.api.getOverview(ctx.experiment);
        if (dom.parseHash().path !== 'phase-results') return;
        renderResults(root, ctx, fresh);
      } catch (_error) {
        // Keep the last complete snapshot visible and retry on the next interval.
        schedulePolling(root, ctx, data);
      }
    }, 5000);
  }

  RB.pages['phase-results'] = async function renderPhaseResults(root, ctx) {
    stopPolling();
    const data = await RB.api.getOverview(ctx.experiment);
    renderResults(root, ctx, data);
  };
})();
