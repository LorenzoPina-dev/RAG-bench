/* Dataset profiling: persistent Qwen token cache and synchronized gold comparison. */
(function () {
  const RB = (window.RB = window.RB || {});
  const dom = RB.dom;
  const state = { subset: null, role: 'comparison', samples: 200, requestId: 0 };

  function fmt(value, digits) {
    if (value == null || !Number.isFinite(Number(value))) return '—';
    return Number(value).toLocaleString('it-IT', {
      maximumFractionDigits: digits == null ? 1 : digits
    });
  }
  function percent(value) {
    return value == null ? '—' : String(fmt(Number(value) * 100, 1)) + '%';
  }
  function kpi(label, value, foot) {
    return '<div class="bench-kpi-card overview-kpi"><div class="bench-kpi-label">' +
      dom.esc(label) + '</div><div class="bench-kpi-value dataset-kpi-value">' +
      dom.esc(value) + '</div><div class="bench-kpi-foot">' +
      dom.esc(foot || '') + '</div></div>';
  }
  function histogram(values, title, foot) {
    const data = (values || []).map(Number).filter(Number.isFinite);
    if (!data.length) {
      return '<section class="bench-panel"><h3>' + dom.esc(title) +
        '</h3><div class="chart-empty">Nessun dato disponibile.</div></section>';
    }
    const min = Math.min.apply(null, data);
    const max = Math.max.apply(null, data);
    const range = max - min;
    const bins = 12;
    const counts = Array(bins).fill(0);
    const span = max - min || 1;
    data.forEach((value) => {
      counts[Math.min(bins - 1, Math.floor(((value - min) / span) * bins))] += 1;
    });
    const peak = Math.max.apply(null, counts.concat([1]));
    const bars = counts.map((count) =>
      '<div class="dataset-histogram-bin" title="' + count + ' record">' +
        '<span class="dataset-histogram-count">' + (count || '') + '</span>' +
        '<div class="dataset-histogram-bar" style="height:' +
        Math.max(2, count / peak * 100) + '%"></div></div>'
    ).join('');
    const axisPrecision = range >= 4 ? 0 : range >= 0.4 ? 1 : 2;
    const axis = range === 0
      ? '<span class="dataset-histogram-tick is-center">' + fmt(min, 0) + '</span>'
      : [0, 0.25, 0.5, 0.75, 1].map((fraction, index) =>
          '<span class="dataset-histogram-tick tick-' + index + '">' +
          fmt(min + range * fraction, axisPrecision) + '</span>'
        ).join('');
    return '<section class="bench-panel chart-panel"><h3>' + dom.esc(title) +
      '</h3><p class="panel-sub">' + fmt(data.length, 0) + ' osservazioni' +
      (foot ? ' · ' + dom.esc(foot) : '') + '</p><div class="dataset-histogram">' +
      bars + '</div><div class="dataset-histogram-axis" aria-label="Scala orizzontale: minimo, quartili e massimo">' +
      axis + '</div></section>';
  }
  function coverageRow(label, count, ratio, total) {
    const pct = Math.max(0, Math.min(100, Number(ratio || 0) * 100));
    return '<div class="dataset-coverage-row"><span>' + dom.esc(label) +
      '</span><div class="dataset-coverage-track" role="progressbar" aria-valuenow="' +
      pct.toFixed(1) + '" aria-valuemin="0" aria-valuemax="100"><div class="' +
      'dataset-coverage-fill" style="width:' + pct + '%"></div></div><strong>' +
      fmt(count, 0) + ' / ' + fmt(total, 0) + ' · ' + percent(ratio) + '</strong></div>';
  }
  function roleOptions(options, selected) {
    const labels = { exploration: 'Train', comparison: 'Validation', confirmation: 'Test' };
    return (options || []).map((item) =>
      '<option value="' + dom.attr(item.value) + '"' +
      (item.value === selected ? ' selected' : '') + '>' +
      dom.esc(labels[item.value] || item.label || item.value) + ' · ' +
      dom.esc(item.split) + '</option>'
    ).join('');
  }
  function tasksTable(tasks) {
    if (!tasks.length) return '<div class="chart-empty">Nessun task nel campione.</div>';
    const rows = tasks.map((row, index) => {
      const number = index + 1;
      return '<tr>' +
        '<td class="dataset-task-number"><button type="button" class="dataset-task-link" data-task-id="' +
        dom.attr(row.task_id || '') + '" aria-label="Apri il task numero ' + number +
        '" title="ID originale: ' + dom.attr(row.task_id || '') + '" aria-expanded="false">' +
        fmt(number, 0) + '</button></td>' +
        '<td>' + fmt(row.documents, 0) + '</td>' +
        '<td>' + fmt(row.sentences, 0) + '</td>' +
        '<td>' + fmt(row.document_tokens_embedding, 0) + '</td>' +
        '<td>' + fmt(row.question_tokens_embedding, 0) + '</td>' +
        '<td>' + fmt(row.gold_variants, 0) + '</td>' +
        '<td>' + fmt(row.relevant_annotations, 0) + '</td>' +
        '<td>' + fmt(row.utilized_annotations, 0) + '</td>' +
        '</tr>';
    }).join('');
    return '<div class="table-wrap"><table class="data-table dataset-task-table">' +
      '<thead><tr><th>#</th><th>Doc.</th><th>Frasi</th><th>Token doc.</th>' +
      '<th>Token domanda</th><th>Gold</th><th>Rilevanti</th><th>Utilizzati</th></tr></thead>' +
      '<tbody>' + rows + '</tbody></table></div>';
  }
  function provenanceTable(annotators, generators, responseStats, chunkConfigs) {
    const annotationRows = Object.entries(annotators || {}).map(([name, count]) => ({
      role: 'Annotatore gold', name, count, details: null
    }));
    const responseRows = Object.entries(generators || {}).map(([name, count]) => ({
      role: 'Generatore risposta', name, count,
      details: (responseStats || {})[name] || {}
    }));
    const rows = [...annotationRows, ...responseRows];
    if (!rows.length) return '<div class="chart-empty">Nessuna annotazione o risposta variante rilevata.</div>';
    const headers = '<thead><tr><th>Ruolo</th><th>Modello</th><th>Varianti distinte</th>' +
      '<th>Token medi risposta</th><th>Chunk stimati</th></tr></thead>';
    const body = rows.map((row) => {
      const meanTokens = row.details ? fmt(row.details.mean_tokens, 1) : '—';
      const means = row.details && row.details.mean_chunks
        ? chunkConfigs.map((config) => {
            const key = chunkKey(config);
            return '<span class="dataset-chunk-stat">' +
              dom.esc(chunkLabel(config)) + ': <strong>' +
              fmt(row.details.mean_chunks[key], 1) + '</strong></span>';
          }).join('')
        : '—';
      return '<tr><td>' + dom.esc(row.role) + '</td><td><strong>' +
        dom.esc(row.name) + '</strong></td><td>' + fmt(row.count, 0) +
        '</td><td>' + meanTokens + '</td><td><div class="dataset-chunk-stats">' +
        means + '</div></td></tr>';
    }).join('');
    return '<div class="table-wrap"><table class="data-table dataset-provenance-table">' +
      headers + '<tbody>' + body + '</tbody></table></div>' +
      '<p class="panel-sub">Le annotazioni gold vengono contate una volta per task, annotatore e contenuto gold distinto. Le risposte generate restano separate per modello e vengono tokenizzate con Qwen3.5-9B.</p>';
  }
  function chunkKey(config) {
    const overlap = Math.round(Number(config.overlap_ratio || 0) * 100);
    return String(config.chunk_size) + '_overlap_' + overlap;
  }
  function chunkLabel(config) {
    return String(config.chunk_size) + ' token · overlap ' +
      fmt(Number(config.overlap_ratio || 0) * 100, 0) + '%';
  }
  function tokenizerNote(tokenizers, tokenCache) {
    const embedding = (tokenizers || {}).embedding || {};
    const generation = (tokenizers || {}).generation || {};
    const warnings = [];
    if (!embedding.available) warnings.push(
      'Tokenizer embedding non disponibile: ' + (embedding.error || 'nessun dato tokenizzato')
    );
    if (generation.error) warnings.push(
      'Tokenizer generazione non disponibile: ' + generation.error
    );
    const embCache = (tokenCache || {}).embedding || {};
    const genCache = (tokenCache || {}).generation || {};
    const cacheInfo = [];
    if (embCache.file) cacheInfo.push(
      'Embedding: ' + fmt(embCache.newly_tokenized, 0) + ' nuovi testi, ' +
      fmt(embCache.cache_hits, 0) + ' già in cache'
    );
    if (genCache.file) cacheInfo.push(
      'Risposte: ' + fmt(genCache.newly_tokenized, 0) + ' nuovi testi, ' +
      fmt(genCache.cache_hits, 0) + ' già in cache'
    );
    return (warnings.length
      ? '<p class="dataset-tokenizer-warning">' + dom.esc(warnings.join(' · ')) + '</p>'
      : '') +
      '<p class="fine-print">Documenti e domande: Qwen3-Embedding-0.6B. Risposte generate: Qwen3.5-9B. Conteggio con encode(add_special_tokens=False). ' +
      'I token dei documenti sono salvati in un archivio persistente content-addressed e i totali vengono sommati dai conteggi dei documenti unici. ' +
      dom.esc(cacheInfo.join(' · ') || 'Cache token persistente disponibile') + '.</p>';
  }
  function responseChunkHistograms(distributions, configs) {
    const values = (distributions || {}).response_chunks || {};
    return configs.map((config) =>
      histogram(values[chunkKey(config)] || [],
        'Chunk stimati per risposta · ' + chunkLabel(config),
        'finestre fixed teoriche')
    ).join('');
  }
  function variantPane(variant, index, total) {
    const documents = variant.documents || [];
    const body = documents.map((document) => {
      const sentences = (document.sentences || []).map((sentence) => {
        const label = '[' + dom.esc(sentence.sentence_id || '?') + '] ';
        const text = dom.esc(sentence.text || '');
        return sentence.is_gold
          ? '<mark class="dataset-gold-sentence">' + label + text + '</mark>'
          : '<p class="dataset-source-sentence">' + label + text + '</p>';
      }).join('');
      return '<section class="dataset-document-block"><h4>Documento ' +
        (Number(document.document_index) + 1) + '</h4>' +
        (sentences || '<p class="panel-sub">Nessuna frase estratta.</p>') +
        '</section>';
    }).join('');
    const matched = variant.matched_gold_keys || [];
    const missing = variant.missing_gold_keys || [];
    const missingHtml = missing.length
      ? '<p class="dataset-missing-gold"><strong>Chiavi gold senza corrispondenza:</strong> ' +
        dom.esc(missing.join(', ')) + '</p>'
      : '';
    const sourceCount = (variant.source_record_ids || []).length;
    const originalAnnotator = String(variant.annotating_model_name || 'Modello annotatore non specificato');
    const sourceGenerators = [...new Set((variant.source_generators || [])
      .map((item) => String(item.generation_model_name || '').trim())
      .filter(Boolean))];
    const generatorHtml = '<p class="dataset-variant-generators"><strong>Modello/i che ha/hanno generato la risposta associata:</strong> ' +
      (sourceGenerators.length
        ? sourceGenerators.map((name) => dom.esc(name)).join(', ')
        : 'non disponibile nei dati sorgente') + '</p>';
    return '<article class="dataset-variant-pane"><header class="dataset-variant-header">' +
      '<h4>' + (total > 1 ? 'Annotazione ' + (index + 1) + '/' + total + ' · ' : '') +
      dom.esc(originalAnnotator) +
      '</h4><span>' + fmt(matched.length, 0) + ' / ' +
      fmt(variant.gold_sentence_count, 0) + ' frasi gold mappate' +
      (sourceCount > 1 ? ' · ' + fmt(sourceCount, 0) + ' righe sorgente consolidate' : '') +
      '</span></header>' + generatorHtml + missingHtml +
      '<div class="' + (total > 1 ? 'dataset-variant-scroll' : 'dataset-variant-scroll is-single') +
      '"' + (total > 1 ? ' data-sync-scroll="true"' : '') + '>' +
      (body || '<p class="chart-empty">Nessun testo sorgente disponibile.</p>') +
      '</div></article>';
  }
  function taskDetailMarkup(detail) {
    const variants = detail.gold_variants || [];
    const question = '<div class="dataset-selected-question"><span class="control-label">Domanda selezionata</span>' +
      '<p class="dataset-task-question">' + dom.esc(detail.question || 'Domanda non disponibile') + '</p></div>';
    if (!variants.length) {
      return '<section class="bench-panel dataset-task-detail"><h3>Dettaglio task</h3>' +
        question + '<p class="chart-empty">Nessuna variante gold disponibile.</p></section>';
    }
    const panes = variants.map((variant, index) => variantPane(variant, index, variants.length)).join('');
    const comparisonClass = variants.length > 1 ? ' is-comparison' : ' is-single';
    const annotatorNames = [...new Set(variants
      .map((variant) => String(variant.annotating_model_name || '').trim())
      .filter(Boolean))];
    const annotatorTitle = annotatorNames.length
      ? annotatorNames.join(' · ')
      : 'modello annotatore non specificato';
    return '<section class="bench-panel dataset-task-detail"><div class="panel-head"><div>' +
      '<h3>Testo e annotazioni gold (' + dom.esc(annotatorTitle) + ')</h3><p class="panel-sub">' +
      (variants.length > 1
        ? 'Due annotazioni distinte affiancate. Scorrendo una colonna con la rotellina, anche l’altra segue la stessa posizione.'
        : 'Una sola annotazione gold distinta per questo task: viene mostrata una sola copia del testo.') +
      '</p></div></div>' + question +
      (detail.annotation_conflict
        ? '<p class="dataset-conflict-note">Le annotazioni gold sono discordanti: ogni annotatore viene mostrato separatamente.</p>'
        : '') +
      '<div class="dataset-gold-comparison' + comparisonClass + '">' + panes + '</div></section>';
  }
  function bindSynchronizedScroll(root) {
    const panes = Array.from(root.querySelectorAll('[data-sync-scroll="true"]'));
    if (panes.length < 2) return;
    let syncing = false;
    panes.forEach((source) => source.addEventListener('scroll', () => {
      if (syncing) return;
      syncing = true;
      const sourceMaxY = Math.max(0, source.scrollHeight - source.clientHeight);
      const sourceMaxX = Math.max(0, source.scrollWidth - source.clientWidth);
      const yRatio = sourceMaxY ? source.scrollTop / sourceMaxY : 0;
      const xRatio = sourceMaxX ? source.scrollLeft / sourceMaxX : 0;
      panes.forEach((target) => {
        if (target === source) return;
        const targetMaxY = Math.max(0, target.scrollHeight - target.clientHeight);
        const targetMaxX = Math.max(0, target.scrollWidth - target.clientWidth);
        target.scrollTop = yRatio * targetMaxY;
        target.scrollLeft = xRatio * targetMaxX;
      });
      window.requestAnimationFrame(() => { syncing = false; });
    }, { passive: true }));
  }
  function render(root, ctx, data) {
    const profile = data.profile || {};
    const summary = profile.summary || {};
    const dist = profile.distributions || {};
    const tasks = profile.tasks || [];
    const annotators = summary.annotators || {};
    const generators = summary.generators || {};
    const chunkConfigs = profile.response_chunk_configs || [];
    const total = Number(summary.tasks || 0);
    const splitLabel = (data.split_options.find((item) => item.value === data.role) || {}).split || data.split;
    const coverage = [
      ['Task con annotazioni rilevanti', summary.tasks_with_relevant_annotations, summary.relevant_annotation_coverage],
      ['Task con annotazioni utilizzate', summary.tasks_with_utilized_annotations, summary.utilized_annotation_coverage],
      ['Task con reference verificata', summary.tasks_with_verified_reference, summary.verified_reference_coverage]
    ];
    const coverageHtml = coverage.map((row) =>
      coverageRow(row[0], row[1] || 0, row[2], total)
    ).join('');
    const chunkConfigSummary = chunkConfigs.map((config) => chunkLabel(config)).join(' · ');
    root.innerHTML = dom.pageHeading({
      eyebrow: '01 / DATASET',
      title: 'Analisi del dataset',
      description: 'Documenti unici tokenizzati una sola volta, cache persistente e analisi separata delle risposte generate.',
      actions: '<button type="button" class="btn btn-secondary" id="dataset-refresh">Aggiorna analisi</button>'
    }) +
    '<section class="bench-panel"><div class="dataset-filter-bar">' +
      '<label class="control-group"><span class="control-label">Subset</span><select id="dataset-subset" class="param-input">' +
      data.subsets.map((value) => '<option value="' + dom.attr(value) + '"' +
        (value === data.subset ? ' selected' : '') + '>' + dom.esc(value) + '</option>').join('') +
      '</select></label><label class="control-group"><span class="control-label">Partizione</span><select id="dataset-role" class="param-input">' +
      roleOptions(data.split_options, data.role) + '</select></label><label class="control-group"><span class="control-label">Campioni (0 = tutti)</span>' +
      '<input id="dataset-samples" type="number" min="0" max="50000" step="1" class="param-input" value="' +
      dom.attr(data.sample_limit) + '"></label><span class="toolbar-meta">Seed ' +
      fmt(data.seed, 0) + ' · split ' + dom.esc(splitLabel) + '</span></div></section>' +
    '<div class="bench-kpi-grid overview-kpis">' +
      kpi('Task analizzati', fmt(total, 0), fmt(summary.unique_tasks, 0) + ' task univoci') +
      kpi('Documenti', fmt(summary.documents, 0), fmt(summary.unique_documents, 0) + ' documenti unici') +
      kpi('Token corpus · documenti unici', fmt(summary.corpus_tokens_embedding, 0), 'Qwen3-Embedding-0.6B') +
      kpi('Token occorrenze documenti', fmt(summary.document_occurrence_tokens_embedding, 0), 'Include le ripetizioni tra task') +
      kpi('Annotazioni gold distinte', fmt(summary.gold_variants, 0), fmt(Object.values(annotators).reduce((a,b)=>a+Number(b||0),0), 0) + ' assegnazioni annotatore-task') +
      kpi('Risposte generate', fmt(summary.response_variants, 0), 'Qwen3.5-9B usato solo sulle risposte') +
    '</div><div class="dataset-analysis-grid">' +
      histogram(dist.document_tokens_embedding, 'Token per documento · documenti unici') +
      histogram(dist.question_tokens_embedding, 'Token per domanda · embedding') +
      histogram(dist.document_tokens_embedding_per_task, 'Token documenti totali per task') +
      histogram(dist.response_tokens_generation, 'Token per risposta generata · generatore') +
      histogram(dist.documents_per_task, 'Documenti unici per task') +
      histogram(dist.sentences_per_task, 'Frasi per task') +
      '<section class="bench-panel"><h3>Copertura delle annotazioni</h3>' +
      '<p class="panel-sub">Ogni gold distinta viene conteggiata una volta per task e annotatore.</p>' +
      coverageHtml + '</section>' +
      responseChunkHistograms(dist, chunkConfigs) +
    '</div>' + tokenizerNote(profile.tokenizers, profile.token_cache) +
    '<section class="bench-panel"><div class="panel-head"><div><h3>Annotatori e generatori</h3>' +
      '<p class="panel-sub">Le annotazioni gold sono deduplicate dalle ripetizioni per generatore. Le risposte restano distinte per modello.</p></div></div>' +
      provenanceTable(annotators, generators, summary.response_stats_by_generator, chunkConfigs) +
      '<p class="fine-print">Stima chunk fixed per le configurazioni: ' + dom.esc(chunkConfigSummary) +
      '. Sono conteggi teorici dai token della risposta, non chunk realmente materializzati dal chunker.</p></section>' +
    '<section class="bench-panel"><div class="panel-head"><div><h3>Task del dataset</h3><p class="panel-sub">' +
      fmt(profile.tasks_total == null ? tasks.length : profile.tasks_total, 0) +
      ' task totali; ' + fmt(tasks.length, 0) +
      ' task visibili nella tabella. Seleziona il numero progressivo per aprire domanda e testi annotati.</p></div></div>' +
      tasksTable(tasks) +
      '<div id="dataset-task-detail" class="dataset-task-detail-host"><p class="chart-empty">Seleziona un ID per mostrare la domanda e il testo con le frasi gold evidenziate.</p></div></section>' +
    '<p class="fine-print">Cache persistente: ' + dom.esc((profile.token_cache || {}).directory || 'results/dataset_analysis/token_counts') +
      '. I documenti identici condividono lo stesso conteggio SHA-256; i token del corpus sono la somma dei documenti unici.</p>';

    const reload = async () => {
      state.subset = root.querySelector('#dataset-subset').value;
      state.role = root.querySelector('#dataset-role').value;
      state.samples = Math.max(0, Number.parseInt(
        root.querySelector('#dataset-samples').value || '0', 10
      ) || 0);
      await load(root, ctx);
    };
    ['#dataset-refresh', '#dataset-subset', '#dataset-role', '#dataset-samples'].forEach((selector) => {
      const element = root.querySelector(selector);
      element.addEventListener(selector === '#dataset-refresh' ? 'click' : 'change', reload);
    });

    let detailRequestId = 0;
    const detailHost = root.querySelector('#dataset-task-detail');
    async function openTask(taskId, button) {
      const requestId = ++detailRequestId;
      root.querySelectorAll('.dataset-task-link').forEach((item) =>
        item.setAttribute('aria-expanded', item === button ? 'true' : 'false')
      );
      detailHost.innerHTML = '<p class="chart-empty">Caricamento dei testi e delle annotazioni…</p>';
      try {
        const detail = await RB.api.getDatasetTask(data.subset, data.role, data.sample_limit, taskId);
        if (requestId !== detailRequestId) return;
        detailHost.innerHTML = taskDetailMarkup(detail);
        bindSynchronizedScroll(detailHost);
      } catch (error) {
        if (requestId !== detailRequestId) return;
        detailHost.innerHTML = '<p class="dataset-tokenizer-warning">Dettaglio non disponibile: ' +
          dom.esc(error.message || String(error)) + '</p>';
      }
    }
    root.querySelectorAll('.dataset-task-link').forEach((button) => {
      button.addEventListener('click', () =>
        openTask(button.getAttribute('data-task-id'), button)
      );
    });
  }

  async function load(root, ctx) {
    const requestId = ++state.requestId;
    root.innerHTML = '<div class="page-loading"><div class="skeleton-line skeleton-title"></div>' +
      '<div class="skeleton-panels"><div class="skeleton-panel"></div>' +
      '<div class="skeleton-panel"></div></div></div>';
    try {
      const subsets = (ctx.context.dataset && ctx.context.dataset.subsets) || ['techqa'];
      if (!state.subset || !subsets.includes(state.subset)) state.subset = subsets[0];
      const data = await RB.api.getDatasetAnalysis(state.subset, state.role, state.samples);
      if (requestId === state.requestId) render(root, ctx, data);
    } catch (error) {
      if (requestId !== state.requestId) return;
      root.innerHTML = dom.pageHeading({
        title: 'Analisi del dataset',
        description: 'Non è stato possibile generare il profilo richiesto.'
      }) + '<section class="bench-panel error-panel">' +
        dom.emptyState('Analisi non disponibile', error.message || String(error),
          '<button type="button" class="btn btn-primary" id="dataset-retry">Riprova</button>') +
        '</section>';
      const retry = root.querySelector('#dataset-retry');
      if (retry) retry.addEventListener('click', () => load(root, ctx));
    }
  }

  RB.pages.dataset = async function renderDataset(root, ctx) {
    await load(root, ctx);
  };
})();
