/* Dataset profiling: descriptive statistics and annotation coverage. */
(function () {
  const RB = (window.RB = window.RB || {});
  const dom = RB.dom;
  const state = { subset: null, role: 'comparison', samples: 200, requestId: 0 };
  function fmt(value, digits) {
    if (value == null || !Number.isFinite(Number(value))) return '—';
    return Number(value).toLocaleString('it-IT', { maximumFractionDigits: digits == null ? 1 : digits });
  }
  function percent(value) { return value == null ? '—' : String(fmt(Number(value) * 100, 1)) + '%'; }
  function kpi(label, value, foot) {
    return '<div class="bench-kpi-card overview-kpi"><div class="bench-kpi-label">' + dom.esc(label) +
      '</div><div class="bench-kpi-value dataset-kpi-value">' + dom.esc(value) +
      '</div><div class="bench-kpi-foot">' + dom.esc(foot || '') + '</div></div>';
  }
  function histogram(values, title) {
    const data = (values || []).map(Number).filter(Number.isFinite);
    if (!data.length) return '<section class="bench-panel"><h3>' + dom.esc(title) + '</h3><div class="chart-empty">Nessun dato disponibile.</div></section>';
    const min = Math.min.apply(null, data), max = Math.max.apply(null, data), bins = 12;
    const counts = Array(bins).fill(0), span = max - min || 1;
    data.forEach((value) => { counts[Math.min(bins - 1, Math.floor(((value - min) / span) * bins))] += 1; });
    const peak = Math.max.apply(null, counts.concat([1]));
    const bars = counts.map((count) => '<div class="dataset-histogram-bin" title="' + count + ' record">' +
      '<span class="dataset-histogram-count">' + (count || '') + '</span>' +
      '<div class="dataset-histogram-bar" style="height:' + Math.max(2, count / peak * 100) + '%"></div></div>').join('');
    return '<section class="bench-panel chart-panel"><h3>' + dom.esc(title) + '</h3><p class="panel-sub">' +
      fmt(data.length, 0) + ' osservazioni</p><div class="dataset-histogram">' + bars + '</div>' +
      '<div class="dataset-histogram-axis"><span>' + fmt(min, 0) + '</span><span>' + fmt(max, 0) + '</span></div></section>';
  }
  function coverageRow(label, count, ratio, total) {
    const pct = Math.max(0, Math.min(100, Number(ratio || 0) * 100));
    return '<div class="dataset-coverage-row"><span>' + dom.esc(label) +
      '</span><div class="dataset-coverage-track" role="progressbar" aria-valuenow="' + pct.toFixed(1) +
      '" aria-valuemin="0" aria-valuemax="100"><div class="dataset-coverage-fill" style="width:' + pct +
      '%"></div></div><strong>' + fmt(count, 0) + ' / ' + fmt(total, 0) + ' · ' + percent(ratio) + '</strong></div>';
  }
  function roleOptions(options, selected) {
    const labels = { exploration: 'Train', comparison: 'Validation', confirmation: 'Test' };
    return (options || []).map((item) => '<option value="' + dom.attr(item.value) + '"' +
      (item.value === selected ? ' selected' : '') + '>' + dom.esc(labels[item.value] || item.label || item.value) +
      ' · ' + dom.esc(item.split) + '</option>').join('');
  }
  function tasksTable(tasks) {
    if (!tasks.length) return '<div class="chart-empty">Nessun task nel campione.</div>';
    const rows = tasks.slice(0, 20).map((row) => '<tr><td><strong>' + dom.esc(row.task_id || '—') +
      '</strong></td><td>' + fmt(row.documents, 0) + '</td><td>' + fmt(row.sentences, 0) +
      '</td><td>' + fmt(row.document_words, 0) + '</td><td>' + fmt(row.question_words, 0) +
      '</td><td>' + fmt(row.relevant_annotations, 0) + '</td><td>' + fmt(row.gold_variants, 0) + '</td></tr>').join('');
    return '<div class="table-wrap"><table class="data-table"><thead><tr><th>Task</th><th>Documenti</th><th>Frasi</th>' +
      '<th>Parole documenti</th><th>Parole domanda</th><th>Annotazioni gold</th><th>Varianti</th></tr></thead><tbody>' +
      rows + '</tbody></table></div>';
  }
  function render(root, ctx, data) {
    const profile = data.profile || {}, summary = profile.summary || {}, dist = profile.distributions || {};
    const tasks = profile.tasks || [], annotators = Object.entries(summary.annotators || {});
    const total = Number(summary.tasks || 0);
    const splitLabel = (data.split_options.find((item) => item.value === data.role) || {}).split || data.split;
    const coverage = [
      ['Task con annotazioni rilevanti', summary.tasks_with_relevant_annotations, summary.relevant_annotation_coverage],
      ['Task con annotazioni utilizzate', summary.tasks_with_utilized_annotations, summary.utilized_annotation_coverage],
      ['Task con reference verificata', summary.tasks_with_verified_reference, summary.verified_reference_coverage]
    ];
    const coverageHtml = coverage.map((row) => coverageRow(row[0], row[1] || 0, row[2], total)).join('');
    const annotatorRows = annotators.map((item) => '<tr><td><strong>' + dom.esc(item[0]) +
      '</strong></td><td>' + fmt(item[1], 0) + '</td></tr>').join('');
    root.innerHTML = dom.pageHeading({
      eyebrow: '01 / DATASET', title: 'Analisi del dataset',
      description: 'Profilazione descrittiva del subset: struttura dei documenti, copertura delle annotazioni e disponibilità del gold.',
      actions: '<button type="button" class="btn btn-secondary" id="dataset-refresh">Aggiorna analisi</button>'
    }) +
    '<section class="bench-panel"><div class="dataset-filter-bar">' +
      '<label class="control-group"><span class="control-label">Subset</span><select id="dataset-subset" class="param-input">' +
      data.subsets.map((value) => '<option value="' + dom.attr(value) + '"' + (value === data.subset ? ' selected' : '') + '>' + dom.esc(value) + '</option>').join('') +
      '</select></label><label class="control-group"><span class="control-label">Partizione</span><select id="dataset-role" class="param-input">' +
      roleOptions(data.split_options, data.role) + '</select></label><label class="control-group"><span class="control-label">Campioni (0 = tutti)</span>' +
      '<input id="dataset-samples" type="number" min="0" max="50000" step="1" class="param-input" value="' + dom.attr(data.sample_limit) + '">' +
      '</label><span class="toolbar-meta">Seed ' + fmt(data.seed, 0) + ' · split ' + dom.esc(splitLabel) + '</span></div></section>' +
    '<div class="bench-kpi-grid overview-kpis">' +
      kpi('Task analizzati', fmt(total, 0), fmt(summary.unique_tasks, 0) + ' task univoci') +
      kpi('Documenti', fmt(summary.documents, 0), fmt(summary.mean_documents_per_task, 1) + ' documenti medi per task') +
      kpi('Frasi', fmt(summary.sentences, 0), fmt(summary.mean_sentences_per_task, 1) + ' frasi medie per task') +
      kpi('Varianti gold', fmt(summary.gold_variants, 0), annotators.length + ' annotatori/modelli') +
    '</div><div class="dataset-analysis-grid">' +
      histogram(dist.document_words, 'Lunghezza dei documenti · parole') +
      histogram(dist.documents_per_task, 'Documenti per task') +
      histogram(dist.sentences_per_task, 'Frasi per task') +
      '<section class="bench-panel"><h3>Copertura delle annotazioni</h3><p class="panel-sub">Conteggi sul campione; le varianti gold rimangono separate.</p>' + coverageHtml + '</section>' +
    '</div><section class="bench-panel"><div class="panel-head"><div><h3>Annotatori / modelli gold</h3><p class="panel-sub">Varianti osservate nel campione</p></div></div>' +
      (annotators.length ? '<div class="table-wrap"><table class="data-table"><thead><tr><th>Annotatore</th><th>Varianti</th></tr></thead><tbody>' + annotatorRows + '</tbody></table></div>' :
      '<div class="chart-empty">Nessuna annotazione gold rilevata.</div>') +
    '</section><section class="bench-panel"><div class="panel-head"><div><h3>Dettaglio task</h3><p class="panel-sub">Prime 20 righe; profilo completo: ' +
      fmt(profile.tasks_total == null ? tasks.length : profile.tasks_total, 0) + ' task</p></div></div>' + tasksTable(tasks) + '</section>' +
    '<p class="fine-print">Dataset: ' + dom.esc(profile.dataset_id || '—') + ' · revision: ' + dom.esc(profile.revision || '—') +
      '. Profilazione descrittiva: non usa il Test per selezionare configurazioni.</p>';
    const reload = async () => {
      state.subset = root.querySelector('#dataset-subset').value;
      state.role = root.querySelector('#dataset-role').value;
      state.samples = Math.max(0, Number.parseInt(root.querySelector('#dataset-samples').value || '0', 10) || 0);
      await load(root, ctx);
    };
    ['#dataset-refresh','#dataset-subset','#dataset-role','#dataset-samples'].forEach((selector) => {
      const element = root.querySelector(selector);
      element.addEventListener(selector === '#dataset-refresh' ? 'click' : 'change', reload);
    });
  }
  async function load(root, ctx) {
    const requestId = ++state.requestId;
    root.innerHTML = '<div class="page-loading"><div class="skeleton-line skeleton-title"></div><div class="skeleton-panels"><div class="skeleton-panel"></div><div class="skeleton-panel"></div></div></div>';
    try {
      const subsets = (ctx.context.dataset && ctx.context.dataset.subsets) || ['techqa'];
      if (!state.subset || !subsets.includes(state.subset)) state.subset = subsets[0];
      const data = await RB.api.getDatasetAnalysis(state.subset, state.role, state.samples);
      if (requestId === state.requestId) render(root, ctx, data);
    } catch (error) {
      if (requestId !== state.requestId) return;
      root.innerHTML = dom.pageHeading({title:'Analisi del dataset',description:'Non è stato possibile generare il profilo richiesto.'}) +
        '<section class="bench-panel error-panel">' + dom.emptyState('Analisi non disponibile', error.message || String(error),
        '<button type="button" class="btn btn-primary" id="dataset-retry">Riprova</button>') + '</section>';
      const retry = root.querySelector('#dataset-retry');
      if (retry) retry.addEventListener('click', () => load(root, ctx));
    }
  }
  RB.pages.dataset = async function renderDataset(root, ctx) { await load(root, ctx); };
})();
