/* Dataset profiling: token distributions, annotation provenance and gold inspection. */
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
    const rows = tasks.map((row) => '<tr><td><button type="button" class="dataset-task-link" data-task-id="' +
      dom.attr(row.task_id || '') + '" aria-expanded="false">' + dom.esc(row.question || row.task_id || 'Domanda non disponibile') +
      '</button><small class="dataset-task-id">' + dom.esc(row.task_id || '—') + '</small></td><td>' +
      fmt(row.documents, 0) + '</td><td>' + fmt(row.sentences, 0) + '</td><td>' + fmt(row.document_words, 0) +
      '</td><td>' + fmt(row.question_words, 0) + '</td><td>' + fmt(row.relevant_annotations, 0) +
      '</td><td>' + fmt(row.gold_variants, 0) + '</td></tr>').join('');
    return '<div class="table-wrap"><table class="data-table dataset-task-table"><thead><tr><th>Domanda · clicca per aprire</th>' +
      '<th>Documenti</th><th>Frasi</th><th>Parole documenti</th><th>Parole domanda</th><th>Etichette gold<br>somma varianti</th><th>Varianti</th></tr></thead><tbody>' +
      rows + '</tbody></table></div>';
  }
  function provenanceTable(annotators, generators) {
    const rows = [
      ...Object.entries(annotators || {}).map(([name, count]) => ({ role: 'Annotatore gold', name, count })),
      ...Object.entries(generators || {}).map(([name, count]) => ({ role: 'Generatore risposta', name, count }))
    ];
    if (!rows.length) return '<div class="chart-empty">Nessuna variante gold rilevata.</div>';
    return '<div class="table-wrap"><table class="data-table"><thead><tr><th>Ruolo</th><th>Modello</th><th>Varianti</th></tr></thead><tbody>' +
      rows.map((row) => '<tr><td>' + dom.esc(row.role) + '</td><td><strong>' + dom.esc(row.name) +
        '</strong></td><td>' + fmt(row.count, 0) + '</td></tr>').join('') +
      '</tbody></table></div><p class="panel-sub">L’annotatore produce le etichette gold; il generatore produce la risposta originale. Sono due ruoli distinti e non vanno sommati.</p>';
  }
  function variantContent(variant) {
    const documents = variant.documents || [];
    const body = documents.map((document) => {
      const sentences = (document.sentences || []).map((sentence) => {
        const label = '[' + dom.esc(sentence.sentence_id || '?') + '] ';
        const text = dom.esc(sentence.text || '');
        return sentence.is_gold
          ? '<mark class="dataset-gold-sentence">' + label + text + '</mark>'
          : '<p class="dataset-source-sentence">' + label + text + '</p>';
      }).join('');
      return '<section class="dataset-document-block"><h4>Documento ' + (Number(document.document_index) + 1) +
        '</h4>' + (sentences || '<p class="panel-sub">Nessuna frase estratta.</p>') + '</section>';
    }).join('');
    const matched = variant.matched_gold_keys || [], missing = variant.missing_gold_keys || [];
    const missingHtml = missing.length
      ? '<p class="dataset-missing-gold"><strong>Chiavi gold senza corrispondenza:</strong> ' + dom.esc(missing.join(', ')) + '</p>'
      : '';
    return '<div class="dataset-variant-meta"><span>Annotatore: <strong>' +
      dom.esc(variant.annotating_model_name || 'non specificato') + '</strong></span><span>Generatore: <strong>' +
      dom.esc(variant.generation_model_name || 'non specificato') + '</strong></span><span>Gold mappate: <strong>' +
      fmt(matched.length, 0) + ' / ' + fmt(variant.gold_sentence_count, 0) + '</strong></span></div>' +
      missingHtml + (body || '<p class="chart-empty">Nessuna frase del documento disponibile.</p>');
  }
  function taskDetailMarkup(detail) {
    const variants = detail.gold_variants || [];
    if (!variants.length) return '<section class="bench-panel dataset-task-detail"><h3>Dettaglio domanda</h3>' +
      '<p>' + dom.esc(detail.question || 'Domanda non disponibile') + '</p><p class="chart-empty">Nessuna variante gold disponibile.</p></section>';
    const options = variants.map((variant, index) => {
      const generator = variant.generation_model_name || 'generatore non specificato';
      const annotator = variant.annotating_model_name || 'annotatore non specificato';
      return '<option value="' + index + '">' + dom.esc(generator + ' · annotatore: ' + annotator) + '</option>';
    }).join('');
    return '<section class="bench-panel dataset-task-detail"><div class="panel-head"><div><h3>Dettaglio domanda</h3>' +
      '<p class="panel-sub">Le frasi gold sono evidenziate. Il mapping usa l’ID di documents_sentences e all_relevant_sentence_keys.</p></div></div>' +
      '<p class="dataset-task-question">' + dom.esc(detail.question || 'Domanda non disponibile') + '</p>' +
      (detail.annotation_conflict ? '<p class="dataset-conflict-note">Le varianti contengono annotazioni gold discordanti: vengono mostrate separatamente.</p>' : '') +
      '<label class="control-group dataset-variant-picker"><span class="control-label">Variante gold</span>' +
      '<select id="dataset-gold-variant" class="param-input">' + options + '</select></label>' +
      '<div id="dataset-variant-content">' + variantContent(variants[0]) + '</div></section>';
  }
  function tokenizerNote(tokenizers) {
    const entries = Object.entries(tokenizers || {});
    const unavailable = entries.filter(([, value]) => !value.available);
    if (unavailable.length) {
      return '<p class="dataset-tokenizer-warning">Tokenizzazione non disponibile per: ' +
        unavailable.map(([key, value]) => dom.esc(key + ' (' + value.model + '): ' + (value.error || 'errore'))).join(' · ') +
        '. Le statistiche a parole restano disponibili.</p>';
    }
    return '<p class="fine-print">Token conteggiati con AutoTokenizer.encode(add_special_tokens=False): non includono il template chat, il system prompt o token speciali aggiunti in fase di generazione.</p>';
  }
  function render(root, ctx, data) {
    const profile = data.profile || {}, summary = profile.summary || {}, dist = profile.distributions || {};
    const tasks = profile.tasks || [], annotators = summary.annotators || {}, generators = summary.generators || {};
    const total = Number(summary.tasks || 0);
    const splitLabel = (data.split_options.find((item) => item.value === data.role) || {}).split || data.split;
    const coverage = [
      ['Task con annotazioni rilevanti', summary.tasks_with_relevant_annotations, summary.relevant_annotation_coverage],
      ['Task con annotazioni utilizzate', summary.tasks_with_utilized_annotations, summary.utilized_annotation_coverage],
      ['Task con reference verificata', summary.tasks_with_verified_reference, summary.verified_reference_coverage]
    ];
    const coverageHtml = coverage.map((row) => coverageRow(row[0], row[1] || 0, row[2], total)).join('');
    root.innerHTML = dom.pageHeading({
      eyebrow: '01 / DATASET', title: 'Analisi del dataset',
      description: 'Profilazione descrittiva: struttura, dimensioni in token con i tokenizer effettivi di embedding/generazione e copertura del gold.',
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
      kpi('Varianti gold', fmt(summary.gold_variants, 0), fmt(Object.keys(annotators).length, 0) + ' annotatori distinti') +
      kpi('Token documenti · embedding', fmt(summary.corpus_tokens_embedding, 0), 'Qwen3-Embedding-0.6B · media ' + fmt(summary.mean_document_tokens_embedding, 0) + ' · P90 ' + fmt(summary.p90_document_tokens_embedding, 0)) +
      kpi('Token documenti · generazione', fmt(summary.corpus_tokens_generation, 0), 'Qwen3.5-9B · media ' + fmt(summary.mean_document_tokens_generation, 0) + ' · P90 ' + fmt(summary.p90_document_tokens_generation, 0)) +
    '</div><div class="dataset-analysis-grid">' +
      histogram(dist.document_words, 'Lunghezza dei documenti · parole') +
      histogram(dist.document_tokens_embedding, 'Lunghezza dei documenti · token embedding') +
      histogram(dist.document_tokens_generation, 'Lunghezza dei documenti · token generatore') +
      histogram(dist.document_tokens_embedding_per_task, 'Token documenti totali per task · embedding') +
      histogram(dist.document_tokens_generation_per_task, 'Token documenti totali per task · generatore') +
      histogram(dist.question_tokens_embedding, 'Lunghezza delle domande · token embedding') +
      histogram(dist.question_tokens_generation, 'Lunghezza delle domande · token generatore') +
      histogram(dist.documents_per_task, 'Documenti per task') +
      histogram(dist.sentences_per_task, 'Frasi per task') +
      '<section class="bench-panel"><h3>Copertura delle annotazioni</h3><p class="panel-sub">Conteggi sul campione; le varianti gold discordanti rimangono separate.</p>' + coverageHtml + '</section>' +
    '</div>' + tokenizerNote(profile.tokenizers) +
    '<section class="bench-panel"><div class="panel-head"><div><h3>Annotatori e generatori</h3><p class="panel-sub">Provenienza delle etichette gold e delle risposte originali</p></div></div>' +
      provenanceTable(annotators, generators) +
    '</section><section class="bench-panel"><div class="panel-head"><div><h3>Dettaglio task</h3><p class="panel-sub">Prime 20 righe; profilo completo: ' +
      fmt(profile.tasks_total == null ? tasks.length : profile.tasks_total, 0) + ' task totali; in tabella ' + fmt(tasks.length, 0) + ' disponibili (limite API 200). Clicca la domanda per ispezionare ogni variante gold.</p></div></div>' +
      tasksTable(tasks) + '<div id="dataset-task-detail" class="dataset-task-detail-host"><p class="chart-empty">Seleziona una domanda per mostrare il testo sorgente e le frasi gold evidenziate.</p></div></section>' +
    '<p class="fine-print">Dataset: ' + dom.esc(profile.dataset_id || '—') + ' · revision: ' + dom.esc(profile.revision || '—') +
      '. Il conteggio token misura il testo grezzo, non il prompt completo. La profilazione non usa il Test per selezionare configurazioni.</p>';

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

    let detailRequestId = 0;
    const detailHost = root.querySelector('#dataset-task-detail');
    async function openTask(taskId, button) {
      const requestId = ++detailRequestId;
      root.querySelectorAll('.dataset-task-link').forEach((item) =>
        item.setAttribute('aria-expanded', item === button ? 'true' : 'false')
      );
      detailHost.innerHTML = '<p class="chart-empty">Caricamento del dettaglio gold…</p>';
      try {
        const detail = await RB.api.getDatasetTask(data.subset, data.role, data.sample_limit, taskId);
        if (requestId !== detailRequestId) return;
        detailHost.innerHTML = taskDetailMarkup(detail);
        const picker = detailHost.querySelector('#dataset-gold-variant');
        if (picker) picker.addEventListener('change', () => {
          const variant = (detail.gold_variants || [])[Number(picker.value)];
          detailHost.querySelector('#dataset-variant-content').innerHTML = variantContent(variant || {});
        });
      } catch (error) {
        if (requestId !== detailRequestId) return;
        detailHost.innerHTML = '<p class="dataset-tokenizer-warning">Dettaglio non disponibile: ' + dom.esc(error.message || String(error)) + '</p>';
      }
    }
    root.querySelectorAll('.dataset-task-link').forEach((button) => {
      button.addEventListener('click', () => openTask(button.getAttribute('data-task-id'), button));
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
