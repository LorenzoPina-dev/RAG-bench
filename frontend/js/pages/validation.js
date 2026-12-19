/* Validation Lab · 03 / Analisi comparativa */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  const view = {
    metric: 'recall',
    selectedKey: null,
  };

  function metricLabel(metric) {
    return metric === 'ndcg' ? 'nDCG@10' : 'Recall@10';
  }

  function rowKey(row) {
    return `${row.chunking_configuration_id || row.chunker || ''}|${row.retrieval_configuration_id || row.retriever || ''}`;
  }

  function sortedRows(data) {
    const metric = view.metric === 'ndcg' ? 'ndcg' : 'recall';
    return [...(data.rows || [])].sort((a, b) => Number(b[metric] || 0) - Number(a[metric] || 0));
  }

  function ensureSelection(rows) {
    if (!rows.length) {
      view.selectedKey = null;
      return;
    }
    if (!view.selectedKey || !rows.some((row) => rowKey(row) === view.selectedKey)) {
      view.selectedKey = rowKey(rows[0]);
    }
  }

  function heatmapHtml(rows, metric) {
    const chunkers = [...new Set(rows.map((row) => row.chunker || '—'))];
    const retrievers = [...new Set(rows.map((row) => row.retriever || '—'))];
    if (!chunkers.length || !retrievers.length) {
      return '<div class="chart-empty">Nessun dato per la heatmap.</div>';
    }
    const lookup = new Map();
    rows.forEach((row) => lookup.set(`${row.chunker}|${row.retriever}`, row));
    const values = rows.map((row) => Number(row[metric])).filter((v) => !Number.isNaN(v));
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    return `<div class="heatmap-grid" style="grid-template-columns:140px repeat(${retrievers.length}, minmax(70px, 1fr));">
      <div class="heatmap-corner"></div>
      ${retrievers.map((r) => `<div class="heatmap-col-head">${dom.esc(r)}</div>`).join('')}
      ${chunkers.map((chunker) => `
        <div class="heatmap-row-head">${dom.esc(chunker)}</div>
        ${retrievers.map((retriever) => {
          const row = lookup.get(`${chunker}|${retriever}`);
          if (!row) return `<div class="heatmap-cell is-empty">—</div>`;
          const value = Number(row[metric]);
          const t = (value - min) / span;
          const alpha = 0.12 + t * 0.78;
          const label = metric === 'ndcg' ? dom.fmtNum(row.ndcg, 3) : dom.fmtNum(row.recall, 3);
          return `<button type="button" class="heatmap-cell${rowKey(row) === view.selectedKey ? ' is-selected' : ''}" data-row-key="${dom.attr(rowKey(row))}" style="background:rgba(35,77,184,${alpha.toFixed(2)});color:${t > 0.52 ? '#fff' : 'var(--bench-ink)'}" title="${dom.attr(`${chunker} · ${retriever} · ${metricLabel(metric)} ${label}`)}">${dom.esc(label)}</button>`;
        }).join('')}
      `).join('')}
    </div>
    <p class="heatmap-note">Chiaro → scuro: ${dom.esc(metricLabel(metric))} crescente · cella vuota: dato non disponibile</p>`;
  }

  function rankingHtml(rows) {
    if (!rows.length) {
      return dom.emptyState('Nessuna configurazione valutata', 'Lo snapshot non contiene righe di interazione retrieval per questo esperimento.', `<button type="button" class="btn btn-primary" id="validation-go-studio">Apri Experiment Studio</button>`);
    }
    return `<div class="table-wrap">
      <table class="data-table ranking-table">
        <thead><tr><th>#</th><th>Config.</th><th>Chunker</th><th>Retriever</th><th>Recall@10</th><th>nDCG@10</th><th>Latenza media</th><th>Stato</th></tr></thead>
        <tbody>
          ${rows.map((row, index) => {
            const key = rowKey(row);
            const selected = key === view.selectedKey;
            const status = selected
              ? `<span class="row-status is-selected">✓ Selezionata</span>`
              : `<span class="row-status">◇ Candidata</span>`;
            return `<tr class="clickable-row${selected ? ' is-selected' : ''}" data-row-key="${dom.attr(key)}">
              <td>${String(index + 1).padStart(2, '0')}</td>
              <td><strong>${dom.esc(dom.compactConfig(row.retrieval_configuration_id || row.retriever))}</strong></td>
              <td>${dom.esc(row.chunker || '—')}</td>
              <td>${dom.esc(row.retriever || '—')}</td>
              <td>${dom.fmtNum(row.recall, 3)}</td>
              <td>${dom.fmtNum(row.ndcg, 3)}</td>
              <td>${dom.esc(dom.fmtMs(row.latency_s))}</td>
              <td>${status}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    </div>`;
  }

  function bind(root, data, rerender) {
    root.querySelectorAll('[data-metric-switch]').forEach((button) => {
      button.addEventListener('click', async () => {
        const next = button.dataset.metricSwitch;
        if (next === view.metric) return;
        view.metric = next;
        view.selectedKey = null;
        await rerender(true);
      });
    });
    root.querySelectorAll('[data-metric-tab]').forEach((button) => {
      button.addEventListener('click', () => {
        if (button.dataset.metricTab !== 'retrieval') {
          dom.toast('Questa famiglia di metriche non è ancora persistita: lo snapshot contiene solo valutazioni retrieval.', 'info');
        }
      });
    });
    const selectRow = (key) => {
      if (!key || key === view.selectedKey) return;
      view.selectedKey = key;
      renderCurrent(data, false);
    };
    root.querySelectorAll('[data-row-key]').forEach((el) => {
      el.addEventListener('click', () => selectRow(el.dataset.rowKey));
    });
    const goStudio = root.querySelector('#validation-go-studio');
    if (goStudio) goStudio.addEventListener('click', () => dom.navigate('studio'));
    const goTest = root.querySelector('#validation-go-test');
    if (goTest) goTest.addEventListener('click', () => dom.navigate('test-results'));
  }

  let activeRoot = null;
  let activeCtx = null;
  let activeData = null;

  function renderCurrent(data, rerenderCharts = true) {
    const root = activeRoot;
    if (!root) return;
    RB.charts.purgeRoot(root);
    const rows = sortedRows(data);
    ensureSelection(rows);
    const selectedRow = rows.find((row) => rowKey(row) === view.selectedKey) || null;
    const first = rows[0] || {};
    const metric = view.metric === 'ndcg' ? 'ndcg' : 'recall';
    const splitLabel = first.split ? first.split.charAt(0).toUpperCase() + first.split.slice(1) : 'Validation';
    const queryCount = first.query_count != null ? first.query_count : (selectedRow && selectedRow.query_count) || '—';
    const metricTabs = [
      ['chunking', 'Chunking · Copertura gold'],
      ['embedding', 'Embedding · MRR@10'],
      ['query_processing', 'Query Processing · Δ Recall@10'],
      ['retrieval', 'Retrieval · Recall@10'],
      ['reranking', 'Reranking · nDCG@10'],
      ['generation', 'Generation · Faithfulness'],
    ];

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '03 / ANALISI COMPARATIVA',
        title: 'Risultati',
        description: 'Confronta le configurazioni e analizza qualità, stabilità e latenza sullo split Validation.',
        actions: `<button type="button" class="btn btn-primary" id="validation-go-test">Vai ai risultati Test ${dom.icon('arrowRight', 'btn-icon')}</button>`,
      })}

      <div class="toolbar-chips">
        <span class="info-chip">Split: ${dom.esc(splitLabel)}</span>
        <div class="segmented">
          <button type="button" class="segmented-btn${view.metric === 'recall' ? ' is-active' : ''}" data-metric-switch="recall">Recall@10 · K = 10</button>
          <button type="button" class="segmented-btn${view.metric === 'ndcg' ? ' is-active' : ''}" data-metric-switch="ndcg">nDCG@10 · K = 10</button>
        </div>
        <span class="info-chip">Retriever: tutti</span>
        <span class="toolbar-meta">${rows.length} combinazioni · ${dom.esc(queryCount)} query${selectedRow && selectedRow.recall_n != null ? ` · n=${dom.esc(selectedRow.recall_n)}` : ''}</span>
      </div>

      <div class="metric-tab-strip">
        ${metricTabs.map(([key, label]) => {
          const active = key === 'retrieval';
          return `<button type="button" class="metric-tab${active ? ' is-active' : ''}${active ? '' : ' is-muted'}" data-metric-tab="${key}"${active ? '' : ' title="Metrica non ancora persistita nello snapshot"'}>${dom.esc(label)}${active ? '' : '<span class="metric-tab-soon">n/d</span>'}</button>`;
        }).join('')}
      </div>

      <section class="bench-panel validation-ranking">
        <div class="panel-head">
          <div>
            <h3>Ranking di validazione</h3>
            <p class="panel-sub">Miglior configurazione disponibile per famiglia · ordinata per ${dom.esc(metricLabel(metric))} ↓</p>
          </div>
          <span class="soft-tag">${rows.length} ${rows.length === 1 ? 'COMBINAZIONE' : 'COMBINAZIONI'}</span>
        </div>
        ${rankingHtml(rows)}
      </section>

      ${rows.length ? `
        <div class="charts-two">
          <section class="bench-panel chart-panel">
            <div class="panel-head">
              <div>
                <h3>Heatmap · chunker × retriever</h3>
                <p class="panel-sub">${dom.esc(metricLabel(metric))} disponibile per coppia</p>
              </div>
            </div>
            ${heatmapHtml(rows, metric)}
          </section>
          <section class="bench-panel chart-panel">
            <div class="panel-head">
              <div>
                <h3>Pareto · qualità / latenza</h3>
                <p class="panel-sub">${dom.esc(metricLabel(metric))} ↑ / latenza media retrieval →</p>
              </div>
            </div>
            <div id="validation-pareto" class="chart-box"></div>
            <p class="chart-caption">Configurazioni persistite · tratteggio: frontiera non dominata</p>
          </section>
        </div>

        <div class="charts-three">
          <section class="bench-panel chart-panel">
            <h3>${dom.esc(metricLabel(metric))} per query</h3>
            <p class="panel-sub">${selectedRow ? dom.esc(dom.compactConfig(selectedRow.retrieval_configuration_id || '') + ' · ' + dom.esc(selectedRow.chunker || '') + ' / ' + dom.esc(selectedRow.retriever || '')) : 'Andamento per query'}</p>
            <div id="validation-trend" class="chart-box"></div>
          </section>
          <section class="bench-panel chart-panel">
            <h3>Coordinate parallele</h3>
            <p class="panel-sub">Scala normalizzata · valori alti migliori (latenza invertita)</p>
            <div id="validation-parallel" class="chart-box"></div>
          </section>
          <section class="bench-panel chart-panel">
            <h3>Boxplot · latenza</h3>
            <p class="panel-sub">${dom.esc(queryCount)} query per configurazione · millisecondi</p>
            <div id="validation-box" class="chart-box"></div>
          </section>
        </div>
      ` : `<section class="bench-panel">${dom.emptyState('Nessun dato di validazione', 'Esegui un esperimento completo per popolare la validazione con metriche retrieval reali.', `<button type="button" class="btn btn-primary" id="validation-empty-studio">Apri Experiment Studio</button>`)}</section>`}`;

    bind(root, data, async () => renderCurrent(await fetchData()));
    if (rows.length) {
      RB.charts.pareto(root.querySelector('#validation-pareto'), rows, metric, view.selectedKey);
      RB.charts.queryTrend(root.querySelector('#validation-trend'), selectedRow || rows[0]);
      RB.charts.parallel(root.querySelector('#validation-parallel'), rows, metric);
      RB.charts.latencyBox(root.querySelector('#validation-box'), rows);
      const emptyStudio = root.querySelector('#validation-empty-studio');
      if (emptyStudio) emptyStudio.addEventListener('click', () => dom.navigate('studio'));
    }
  }

  async function fetchData() {
    return RB.api.getValidation(activeCtx.experiment, view.metric);
  }

  RB.pages.validation = async function renderValidation(root, ctx) {
    activeRoot = root;
    activeCtx = ctx;
    const data = await fetchData();
    activeData = data;
    renderCurrent(data);
  };
})();
