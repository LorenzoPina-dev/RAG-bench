/* End-to-end flow inspector: one question, one persisted DAG path, no model re-execution. */
(function () {
  const RB = (window.RB = window.RB || {});
  const dom = RB.dom;
  const PHASES = [
    { key: 'chunking', dataKey: 'chunking', label: 'Chunking' },
    { key: 'embedding', dataKey: 'embedding', label: 'Embedding' },
    { key: 'query_processing', dataKey: 'query_processing', label: 'Query preprocessing' },
    { key: 'retrieval', dataKey: 'retrieval', label: 'Retrieval' },
    { key: 'reranking', dataKey: 'reranking', label: 'Reranking' },
    { key: 'prompting', dataKey: 'generation', label: 'Generazione' },
  ];
  let requestToken = 0;
  let activeData = null;
  let selectionState = null;

  function modelClass(value) {
    const name = String(value || '').toLowerCase();
    if (name.includes('gpt') || name === 'openai') return 'gpt';
    if (name.includes('claude')) return 'claude';
    return 'other';
  }

  function modelBadge(name) {
    const css = modelClass(name);
    return '<span class="flow-gold-badge flow-gold-badge-' + css + '">' +
      dom.esc(name || 'Gold') + '</span>';
  }

  function goldBadges(names) {
    const values = [...new Set((names || []).filter(Boolean))];
    return values.length
      ? '<span class="flow-gold-badges">' + values.map(modelBadge).join('') + '</span>'
      : '<span class="flow-muted">Non gold</span>';
  }

  function selectedConfigurationId(sequence, phaseKey) {
    return String(
      (sequence && sequence.configuration_ids && sequence.configuration_ids[phaseKey]) ||
      (sequence && sequence.node_ids && sequence.node_ids[phaseKey]) || ''
    );
  }

  function configurationLabel(strategy, configuration) {
    const name = String(strategy || 'configurazione').replace(/_/g, ' ');
    const details = Object.entries(configuration || {})
      .filter(([key, value]) => key !== 'strategy' && value !== null && value !== undefined)
      .map(([key, value]) => {
        const rendered = typeof value === 'object' ? JSON.stringify(value) : String(value);
        return key.replace(/_/g, ' ') + '=' + rendered;
      });
    return name + (details.length ? ' · ' + details.join(', ') : '');
  }

  function phaseOptions(sequences, phaseKey) {
    const options = new Map();
    (sequences || []).forEach((sequence) => {
      const id = selectedConfigurationId(sequence, phaseKey);
      if (!id || options.has(id)) return;
      const strategy = (sequence.strategies || {})[phaseKey] ||
        (sequence.techniques || {})[phaseKey] || '';
      const configuration = (sequence.configurations || {})[phaseKey] || {};
      options.set(id, {
        id,
        strategy,
        configuration,
        label: configurationLabel(strategy, configuration),
      });
    });
    return [...options.values()].sort((a, b) => a.label.localeCompare(b.label));
  }

  function initialSelectionState(data) {
    const selected = (data.sequences || []).find(
      (sequence) => sequence.id === data.selected_sequence_id
    ) || data.sequences?.[0] || {};
    const primary = {};
    PHASES.forEach(({ key }) => {
      primary[key] = selectedConfigurationId(selected, key);
    });
    return { experimentId: data.experiment_id, primary, secondary: {} };
  }

  function resolveSequence(sequences, selectedConfigurations) {
    const constraints = Object.entries(selectedConfigurations || {});
    return (sequences || []).find((sequence) => constraints.every(
      ([phaseKey, configurationId]) => {
        const expectedId = String(configurationId || '');
        const actualId = selectedConfigurationId(sequence, phaseKey);
        if (actualId === expectedId) return true;
        // Sparse/BM25 retrieval does not consume an embedding artifact. A
        // selected embedding can therefore be absent on a sparse path, but an
        // empty embedding selection must never silently match a dense path.
        if (phaseKey === 'embedding' && expectedId && !actualId) {
          const retrievalStrategy = String(
            (sequence.strategies || {}).retrieval ||
            (sequence.techniques || {}).retrieval || ''
          ).toLowerCase().replace(/_/g, '-');
          return retrievalStrategy === 'sparse';
        }
        return false;
      }
    )) || null;
  }

  function resolveBranches(data) {
    const sequences = data.sequences || [];
    const primary = resolveSequence(sequences, selectionState.primary);
    const hasComparison = PHASES.some(
      ({ key }) => Boolean(selectionState.secondary[key])
    );
    const secondaryConfigurations = {};
    PHASES.forEach(({ key }) => {
      secondaryConfigurations[key] =
        selectionState.secondary[key] || selectionState.primary[key] || '';
    });
    const secondary = hasComparison
      ? resolveSequence(sequences, secondaryConfigurations)
      : null;
    return { primary, secondary, hasComparison };
  }

  function techniqueSelectMarkup(data, phase, role, selectedId) {
    const options = phaseOptions(data.sequences, phase.key);
    const disabled = options.length === 0;
    const selectionExists = options.some((option) => option.id === selectedId);
    const optionMarkup = options.map((option) =>
      '<option value="' + dom.attr(option.id) + '"' +
      (option.id === selectedId ? ' selected' : '') + '>' +
      dom.esc(option.label) + '</option>'
    ).join('');
    const placeholder = disabled
      ? '<option value="">Nessuna configurazione persistita</option>'
      : role === 'secondary'
        ? '<option value=""' + (!selectionExists ? ' selected' : '') + '>Nessun confronto</option>'
        : '<option value=""' + (!selectionExists ? ' selected' : '') + '>Non vincolato / non presente</option>';
    return '<label class="flow-technique-select"><span>' +
      (role === 'primary' ? 'Ramo 1' : 'Ramo 2') + '</span>' +
      '<select class="flow-select" data-flow-selector data-flow-phase="' +
      dom.attr(phase.key) + '" data-flow-role="' + role + '"' +
      (disabled ? ' disabled' : '') + '>' +
      placeholder + optionMarkup + '</select></label>';
  }

  function flowControls(data) {
    const tasks = data.tasks || [];
    const selectedTask = tasks.find((item) => item.task_id === data.selected_task_id) || tasks[0];
    const controls = PHASES.map((phase) =>
      '<div class="flow-technique-row"><strong>' + dom.esc(phase.label) + '</strong>' +
      techniqueSelectMarkup(data, phase, 'primary', selectionState.primary[phase.key]) +
      techniqueSelectMarkup(data, phase, 'secondary', selectionState.secondary[phase.key] || '') +
      '</div>'
    ).join('');
    return '<div class="flow-controls bench-panel">' +
      '<label class="flow-control flow-question-control"><span>Domanda</span>' +
        '<select id="flow-task-select" class="flow-select">' +
          taskOptions(tasks, selectedTask && selectedTask.task_id) + '</select></label>' +
      '<div class="flow-control-meta"><span>Confronto dei percorsi</span>' +
        '<strong>Il ramo 2 segue il ramo 1 dove è selezionato “Nessun confronto”; quando scegli una seconda tecnica, prosegue con i propri input.</strong></div>' +
    '</div>' +
    '<section class="bench-panel flow-technique-controls">' +
      '<div class="panel-head"><div><h3>Configurazione dei rami</h3>' +
      '<p class="panel-sub">Scegli una configurazione per il ramo 1 e, solo dove vuoi confrontarla, una seconda configurazione per il ramo 2. Le opzioni identificano varianti realmente persistite (inclusi i parametri).</p></div>' +
      '<span class="mini-tag">LINEAGE REALE</span></div>' +
      '<div class="flow-technique-grid">' + controls + '</div>' +
    '</section>';
  }

  function taskOptions(tasks, selectedId) {
    return (tasks || []).map((task, index) => {
      const question = String(task.question || '').replace(/\s+/g, ' ').trim();
      const shortQuestion = question.length > 105 ? question.slice(0, 102) + '…' : question;
      return '<option value="' + dom.attr(task.task_id) + '"' +
        (task.task_id === selectedId ? ' selected' : '') + '>' +
        String(index + 1).padStart(3, '0') + ' · ' + dom.esc(shortQuestion) +
        '</option>';
    }).join('');
  }

  function textWithGold(text, segments, fallbackModels) {
    const source = String(text || '');
    const ranges = (segments || []).map((item) => ({
      start: Math.max(0, Math.min(source.length, Number(item.start) || 0)),
      end: Math.max(0, Math.min(source.length, Number(item.end) || 0)),
      models: item.gold_models || [],
    })).filter((item) => item.end > item.start).sort((a, b) => a.start - b.start);
    if (!ranges.length) {
      return fallbackModels && fallbackModels.length
        ? '<mark class="flow-gold-fallback" title="Chunk gold, ma offset di evidenza non disponibili">' +
          dom.esc(source) + '</mark>'
        : dom.esc(source);
    }
    let html = '';
    let cursor = 0;
    ranges.forEach((range) => {
      if (range.start < cursor) return;
      html += dom.esc(source.slice(cursor, range.start));
      const classes = range.models.length > 1
        ? 'flow-gold-multi'
        : [...new Set(range.models.map(modelClass))]
          .map((name) => 'flow-gold-' + name).join(' ');
      const title = range.models.length ? range.models.join(', ') : 'Gold';
      html += '<mark class="flow-gold-mark ' + classes + '" title="' + dom.attr(title) + '">' +
        dom.esc(source.slice(range.start, range.end)) + '</mark>';
      cursor = range.end;
    });
    html += dom.esc(source.slice(cursor));
    return html;
  }

  function chunkCard(chunk) {
    const offsetLabel = chunk.start_offset != null && chunk.end_offset != null
      ? 'offset ' + chunk.start_offset + '–' + chunk.end_offset
      : 'offset non disponibili';
    return '<article class="flow-chunk-card">' +
      '<div class="flow-chunk-head">' +
        '<div class="flow-chunk-index' + (chunk.gold_models && chunk.gold_models.length ? ' is-gold' : '') + '">' +
          '#' + dom.esc(chunk.index) +
        '</div>' +
        '<div class="flow-chunk-meta"><strong>' + dom.esc(chunk.chunk_id || 'Chunk') + '</strong>' +
          '<small>' + dom.esc(chunk.document_label || 'Documento') + ' · ' +
          dom.esc(offsetLabel) + (chunk.token_count != null ? ' · ' + dom.fmtInt(chunk.token_count) + ' token' : '') +
          '</small></div>' +
        goldBadges(chunk.gold_models) +
      '</div>' +
      '<p class="flow-chunk-text">' + textWithGold(chunk.text, chunk.gold_segments, chunk.gold_models) + '</p>' +
    '</article>';
  }

  function corpusSection(data) {
    const docs = data.documents || [];
    return '<section class="bench-panel flow-panel" id="flow-corpus">' +
      '<div class="panel-head"><div><h3>01 · Corpus e domanda</h3>' +
      '<p class="panel-sub">Il testo sorgente comune ai due rami confrontati.</p></div>' +
      '<span class="mini-tag">' + docs.length + ' DOCUMENTI</span></div>' +
      '<div class="flow-question-card"><div class="flow-kicker">DOMANDA</div><p>' +
        dom.esc(data.question || 'Domanda non disponibile') + '</p></div>' +
      (docs.length ? docs.map((doc) =>
        '<details class="flow-source-document"' + (docs.length === 1 ? ' open' : '') + '>' +
          '<summary>Documento ' + (Number(doc.document_index) + 1) +
          '<span>' + dom.fmtInt(String(doc.text || '').length) + ' caratteri</span></summary>' +
          '<p>' + dom.esc(doc.text || '') + '</p>' +
        '</details>'
      ).join('') : '<div class="chart-empty">Testo sorgente non disponibile.</div>') +
    '</section>';
  }

  function chunkingSection(phase, suffix) {
    const chunks = phase && phase.chunks ? phase.chunks : [];
    return '<section class="bench-panel flow-panel" id="flow-chunking-panel' + (suffix || '') + '">' +
      '<div class="panel-head"><div><h3>02 · Chunking</h3>' +
      '<p class="panel-sub">Ogni scheda è un chunk distinto. Le evidenze gold sono evidenziate nel testo originale del chunk.</p></div>' +
      '<span class="mini-tag">' + chunks.length + ' CHUNK</span></div>' +
      (chunks.length
        ? '<div class="flow-chunk-list">' + chunks.map(chunkCard).join('') + '</div>'
        : '<div class="chart-empty">Nessun artefatto di chunking disponibile per questa domanda.</div>') +
    '</section>';
  }

  function embeddingChart(root, phase, suffix) {
    const target = root.querySelector('#flow-embedding-chart' + (suffix || ''));
    if (!target) return;
    if (!phase || !phase.points || !phase.points.length || !RB.charts.available()) {
      target.innerHTML = '<div class="chart-empty">' +
        (phase && phase.status === 'not_in_sequence'
          ? 'Embedding non richiesto da questo ramo: la tecnica selezionata non usa vettori (ad esempio retrieval sparse/BM25).'
          : phase && phase.status === 'query_vector_missing'
            ? 'Embedding della domanda non disponibile: non è possibile calcolare le distanze.'
            : 'Nessun vettore persistito per questa domanda e configurazione.') +
        '</div>';
      return;
    }
    const points = phase.points;
    const categories = [...points].sort((a, b) => b.index - a.index)
      .map((item) => '#' + item.index);
    const groups = [
      { name: 'Non gold', color: '#91a4c3', select: (item) => !item.gold_models.length },
      { name: 'Gold GPT', color: '#2563eb', select: (item) =>
        item.gold_models.some((name) => modelClass(name) === 'gpt') &&
        !item.gold_models.some((name) => modelClass(name) === 'claude') },
      { name: 'Gold Claude', color: '#d97706', select: (item) =>
        item.gold_models.some((name) => modelClass(name) === 'claude') &&
        !item.gold_models.some((name) => modelClass(name) === 'gpt') },
      { name: 'Gold GPT + Claude', color: '#7c3aed', select: (item) =>
        item.gold_models.some((name) => modelClass(name) === 'gpt') &&
        item.gold_models.some((name) => modelClass(name) === 'claude') },
      { name: 'Gold altro', color: '#0f766e', select: (item) =>
        item.gold_models.length &&
        !item.gold_models.some((name) => ['gpt', 'claude'].includes(modelClass(name))) },
    ];
    const traces = groups.map((group) => {
      const selected = points.filter(group.select);
      return {
        type: 'scatter',
        mode: 'markers',
        name: group.name,
        x: selected.map((item) => item.cosine_distance),
        y: selected.map((item) => '#' + item.index),
        marker: { size: 10, color: group.color, line: { color: '#ffffff', width: 1 } },
        customdata: selected.map((item) => [
          item.chunk_id, item.cosine_similarity, item.gold_models.join(', '), item.text,
        ]),
        hovertemplate: '<b>%{y} · %{customdata[0]}</b><br>Distanza coseno: %{x:.4f}' +
          '<br>Similarità: %{customdata[1]:.4f}<br>Gold: %{customdata[2]}' +
          '<br>%{customdata[3]}<extra>' + group.name + '</extra>',
      };
    }).filter((trace) => trace.x.length);
    RB.charts.plot(target, traces, {
      height: Math.max(330, Math.min(620, points.length * 22 + 105)),
      margin: { l: 75, r: 28, t: 12, b: 55 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { family: 'Inter, system-ui, sans-serif', size: 10, color: '#70819b' },
      xaxis: { title: 'Distanza coseno da embedding domanda (1 − similarità)', rangemode: 'tozero', zeroline: false, gridcolor: '#e8eef6' },
      yaxis: { title: 'Indice chunk', categoryorder: 'array', categoryarray: categories, autorange: 'reversed', gridcolor: '#e8eef6' },
      legend: { orientation: 'h', y: 1.12 },
      hoverlabel: { bgcolor: '#172640', font: { color: '#ffffff' } },
    });
  }

  function embeddingSection(phase, suffix) {
    const points = phase && phase.points ? phase.points : [];
    const distanceValues = points.map((point) => point.cosine_distance).filter(Number.isFinite);
    const meanDistance = distanceValues.length
      ? distanceValues.reduce((sum, value) => sum + value, 0) / distanceValues.length
      : null;
    return '<section class="bench-panel flow-panel" id="flow-embedding-panel' + (suffix || '') + '">' +
      '<div class="panel-head"><div><h3>03 · Embedding</h3>' +
      '<p class="panel-sub">Distanza coseno tra embedding della domanda e embedding dei chunk. I chunk gold sono separati per generatore.</p></div>' +
      '<span class="mini-tag">' + points.length + ' VETTORI</span></div>' +
      '<div class="flow-inline-stats">' +
        '<span>Modello <strong>' + dom.esc((phase && phase.model) || '—') + '</strong></span>' +
        '<span>Dimensione query <strong>' + dom.esc(phase && phase.query_vector_dimension != null ? phase.query_vector_dimension : '—') + '</strong></span>' +
        '<span>Distanza media <strong>' + dom.esc(dom.fmtNum(meanDistance, 4)) + '</strong></span>' +
      '</div>' +
      '<div id="flow-embedding-chart' + (suffix || '') + '" class="flow-embedding-chart"></div>' +
    '</section>';
  }

  function querySection(phase, suffix) {
    const data = phase || {};
    const subquestions = data.subquestions || [];
    let note = 'Nessuna query aggiuntiva registrata.';
    if (data.is_passthrough) note = 'Nessuna trasformazione selezionata: la query originale viene mantenuta.';
    else if (data.error) note = 'La trasformazione è fallita: ' + data.error;
    return '<section class="bench-panel flow-panel" id="flow-query-panel' + (suffix || '') + '">' +
      '<div class="panel-head"><div><h3>04 · Query preprocessing</h3>' +
      '<p class="panel-sub">Confronto tra la domanda iniziale e il testo passato alla fase di retrieval.</p></div>' +
      '<span class="mini-tag">' + (data.available ? 'TRASFORMAZIONE REGISTRATA' : 'PASSTHROUGH') + '</span></div>' +
      '<div class="flow-query-compare">' +
        '<div class="flow-query-box"><div class="flow-kicker">QUERY ORIGINALE</div><p>' +
          dom.esc(data.original_query || '—') + '</p></div>' +
        '<div class="flow-query-arrow">→</div>' +
        '<div class="flow-query-box is-transformed"><div class="flow-kicker">QUERY TRASFORMATA</div><p>' +
          dom.esc(data.transformed_query || '—') + '</p></div>' +
      '</div>' +
      (subquestions.length
        ? '<div class="flow-subquestions"><div class="flow-kicker">QUERY / ESPANSIONI GENERATE</div>' +
          subquestions.map((item, index) => '<div class="flow-subquestion"><span>' +
            String(index + 1).padStart(2, '0') + '</span><p>' + dom.esc(item) + '</p></div>').join('') +
          '</div>'
        : '<p class="panel-sub flow-step-note">' + dom.esc(note) + '</p>') +
    '</section>';
  }

  function rankingList(rows, emptyMessage) {
    if (!rows || !rows.length) return '<div class="chart-empty">' + dom.esc(emptyMessage) + '</div>';
    return '<div class="flow-ranking-list">' + rows.map((item, index) => {
      const gold = item.gold_models || [];
      return '<article class="flow-ranking-row">' +
        '<div class="flow-rank-position">' + String(item.rank || index + 1).padStart(2, '0') + '</div>' +
        '<div class="flow-ranking-index' + (gold.length ? ' is-gold' : '') + '">' +
          (item.chunk_index != null ? '#' + dom.esc(item.chunk_index) : '#—') +
        '</div>' +
        '<div class="flow-ranking-copy"><strong>' + dom.esc(item.chunk_id || 'Chunk non identificato') + '</strong>' +
          '<p>' + dom.esc(item.text || 'Testo chunk non disponibile') + '</p>' +
          (item.score != null ? '<small>Score: ' + dom.esc(dom.fmtNum(item.score, 5)) + '</small>' : '') +
        '</div>' +
        goldBadges(gold) +
      '</article>';
    }).join('') + '</div>';
  }

  function retrievalSection(phase, suffix) {
    const data = phase || {};
    return '<section class="bench-panel flow-panel" id="flow-retrieval-panel' + (suffix || '') + '">' +
      '<div class="panel-head"><div><h3>05 · Retrieval</h3>' +
      '<p class="panel-sub">Ordine restituito dal retriever. Il numero grande a sinistra è la posizione in classifica; il secondo indice identifica il chunk nel documento chunkato.</p></div>' +
      '<span class="mini-tag">' + ((data.ranking || []).length) + ' RISULTATI</span></div>' +
      '<div class="flow-query-used"><span>Query usata</span><strong>' +
        dom.esc(data.query || '—') + '</strong></div>' +
      rankingList(data.ranking, 'Nessun ranking di retrieval persistito per questa domanda.') +
    '</section>';
  }

  function rerankingSection(phase, suffix) {
    const data = phase || {};
    return '<section class="bench-panel flow-panel" id="flow-reranking-panel' + (suffix || '') + '">' +
      '<div class="panel-head"><div><h3>06 · Reranking</h3>' +
      '<p class="panel-sub">La colonna sinistra conserva l’ordine dei candidati in ingresso; quella destra mostra il nuovo ordine prodotto dal reranker. I badge gold rimangono legati allo stesso chunk.</p></div>' +
      '<span class="mini-tag">' + ((data.after || []).length) + ' RISULTATI FINALI</span></div>' +
      '<div class="flow-rerank-grid">' +
        '<div class="flow-rerank-column"><div class="flow-column-title">PRIMA · RETRIEVAL</div>' +
          rankingList(data.before, 'Ranking in ingresso al reranker non disponibile.') + '</div>' +
        '<div class="flow-rerank-column"><div class="flow-column-title">DOPO · RERANKING</div>' +
          rankingList(data.after, 'Ranking in uscita dal reranker non disponibile.') + '</div>' +
      '</div>' +
    '</section>';
  }

  function generationSection(phase, suffix) {
    const data = phase || {};
    const reference = data.reference_answer || '';
    const references = data.references || [];
    const prompt = data.prompt || '';
    let promptNote = 'Prompt non disponibile: nessun artefatto registrato.';
    if (data.prompt_capture_status === 'not_recorded') {
      promptNote = 'Il prompt non è stato catturato negli artefatti di questa run.';
    } else if (data.prompt_capture_status) {
      promptNote = 'Prompt non disponibile. Stato cattura: ' +
        String(data.prompt_capture_status).replace(/_/g, ' ');
    }
    return '<section class="bench-panel flow-panel" id="flow-generation-panel' + (suffix || '') + '">' +
      '<div class="panel-head"><div><h3>07 · Generazione</h3>' +
      '<p class="panel-sub">Prompt effettivamente registrato, risultato prodotto e risposte di riferimento disponibili nel dataset.</p></div>' +
      '<span class="mini-tag">' + (data.available ? 'GENERAZIONE REGISTRATA' : 'NON PRESENTE') + '</span></div>' +
      '<div class="flow-generation-grid">' +
        '<div class="flow-generation-card"><div class="flow-kicker">PROMPT EFFETTIVO</div>' +
          (prompt ? '<pre class="flow-code">' + dom.esc(prompt) + '</pre>' :
            '<div class="flow-missing">' + dom.esc(promptNote) + '</div>') +
          '<div class="flow-model-note">Modello: ' + dom.esc(data.llm_model || '—') + '</div>' +
        '</div>' +
        '<div class="flow-generation-card"><div class="flow-kicker">RISULTATO GENERATO</div>' +
          (data.answer ? '<div class="flow-answer">' + dom.esc(data.answer) + '</div>' :
            '<div class="flow-missing">Risposta generata non disponibile per questa domanda.</div>') +
        '</div>' +
      '</div>' +
      '<div class="flow-reference-grid">' +
        '<div class="flow-reference-card"><div class="flow-kicker">RISPOSTA DI RIFERIMENTO SALVATA</div>' +
          (reference ? '<p>' + dom.esc(reference) + '</p>' :
            '<div class="flow-missing">Nessuna reference_answer registrata in questo artefatto.</div>') +
        '</div>' +
        '<div class="flow-reference-card"><div class="flow-kicker">RISPOSTE ORIGINALI DEL DATASET</div>' +
          (references.length ? references.map((item) =>
            '<div class="flow-source-answer">' + modelBadge(item.model) +
              '<p>' + dom.esc(item.answer) + '</p></div>'
          ).join('') :
            '<div class="flow-missing">Il dataset non espone risposte sorgente per questa domanda.</div>') +
          '<p class="flow-reference-note">Le risposte sorgente sono riferimenti prodotti dai modelli indicati, non una verifica umana indipendente.</p>' +
        '</div>' +
      '</div>' +
    '</section>';
  }

  function renderPhase(phase, payload, suffix) {
    if (!payload) {
      return '<section class="bench-panel flow-panel"><div class="chart-empty">' +
        'Nessun risultato di questo ramo per la fase ' + dom.esc(phase.label) + '.</div></section>';
    }
    switch (phase.key) {
      case 'chunking': return chunkingSection(payload, suffix);
      case 'embedding': return embeddingSection(payload, suffix);
      case 'query_processing': return querySection(payload, suffix);
      case 'retrieval': return retrievalSection(payload, suffix);
      case 'reranking': return rerankingSection(payload, suffix);
      case 'prompting': return generationSection(payload, suffix);
      default: return '<section class="bench-panel flow-panel"><div class="chart-empty">Fase non supportata.</div></section>';
    }
  }

  function branchPhaseLabel(baseData, sequence, phase) {
    if (!sequence) return 'Percorso non trovato';
    const id = selectedConfigurationId(sequence, phase.key);
    const option = phaseOptions(baseData.sequences, phase.key).find((item) => item.id === id);
    return option ? option.label : phase.label;
  }

  function phaseComparisonHtml(baseData, phase, primary, secondary) {
    const primaryNode = primary && primary.sequence
      ? String(primary.sequence.node_ids[phase.key] || '') : '';
    const secondaryNode = secondary && secondary.sequence
      ? String(secondary.sequence.node_ids[phase.key] || '') : '';
    const primaryPayload = primary && primary.data && primary.data.phases
      ? primary.data.phases[phase.dataKey] : null;
    const secondaryPayload = secondary && secondary.data && secondary.data.phases
      ? secondary.data.phases[phase.dataKey] : null;
    const comparisonEnabled = Boolean(secondary);
    let content = '';
    if (!comparisonEnabled) {
      content = renderPhase(phase, primaryPayload, '-primary');
    } else if (primary && secondary && primary.sequence && secondary.sequence &&
        primaryNode && primaryNode === secondaryNode) {
      content = '<div class="flow-shared-note">Questa fase usa lo stesso nodo persistito per entrambi i rami.</div>' +
        renderPhase(phase, primaryPayload || secondaryPayload, '-shared');
    } else {
      const primaryTitle = branchPhaseLabel(baseData, primary && primary.sequence, phase);
      const secondaryTitle = branchPhaseLabel(baseData, secondary && secondary.sequence, phase);
      const primaryMissing = primary && primary.error ? primary.error :
        !primary || !primary.sequence ? 'Nessun percorso persistito corrisponde alla combinazione del ramo 1.' : '';
      const secondaryMissing = secondary && secondary.error ? secondary.error :
        !secondary || !secondary.sequence ? 'Nessun percorso persistito corrisponde alla combinazione del ramo 2.' : '';
      content = '<div class="flow-branch-pair">' +
        '<div class="flow-branch-column"><div class="flow-branch-label">RAMO 1 · ' +
          dom.esc(primaryTitle) + '</div>' +
          (primaryMissing ? '<div class="flow-branch-missing">' + dom.esc(primaryMissing) + '</div>' :
            renderPhase(phase, primaryPayload, '-primary')) +
        '</div>' +
        '<div class="flow-branch-column"><div class="flow-branch-label">RAMO 2 · ' +
          dom.esc(secondaryTitle) + '</div>' +
          (secondaryMissing ? '<div class="flow-branch-missing">' + dom.esc(secondaryMissing) + '</div>' :
            renderPhase(phase, secondaryPayload, '-secondary')) +
        '</div>' +
      '</div>';
    }
    return '<div class="flow-phase-block" id="flow-phase-' + dom.attr(phase.key) +
      '" data-flow-phase="' + dom.attr(phase.key) + '">' + content + '</div>';
  }

  function stepper(primary, secondary) {
    return '<nav class="flow-stepper" aria-label="Fasi della pipeline">' +
      PHASES.map((phase, index) => {
        const primaryAvailable = Boolean(primary && primary.sequence &&
          primary.sequence.node_ids && primary.sequence.node_ids[phase.key]);
        const secondaryAvailable = Boolean(secondary && secondary.sequence &&
          secondary.sequence.node_ids && secondary.sequence.node_ids[phase.key]);
        const available = primaryAvailable || secondaryAvailable;
        return '<button type="button" class="flow-step ' + (available ? 'is-available' : 'is-missing') +
          '" data-flow-scroll="' + dom.attr(phase.key) + '">' +
          '<span class="flow-step-number">' + String(index + 1).padStart(2, '0') + '</span>' +
          '<span class="flow-step-name">' + dom.esc(phase.label) + '</span>' +
          '<span class="flow-step-state">' + (available ? '✓' : '—') + '</span>' +
        '</button>';
      }).join('') +
    '</nav>';
  }

  function executionTraceSection(primaryData, secondaryData) {
    const branchMarkup = (data, label) => {
      if (!data) return '';
      const trace = data.execution_trace || {};
      const rows = PHASES.map((phase) => {
        const record = trace[phase.key];
        if (!record) {
          return '<div class="flow-trace-row is-missing"><strong>' +
            dom.esc(phase.label) + '</strong><span>Step non persistito</span></div>';
        }
        const status = String(record.status || 'completed');
        const timings = Object.entries(record.timings || {})
          .filter(([, value]) => Number.isFinite(Number(value)))
          .map(([key, value]) => key.replace(/_/g, ' ') + ': ' +
            Number(value).toFixed(3) + ' s');
        const artifactIds = [
          ...(record.input_artifact_ids || []),
          ...(record.output_artifact_ids || []),
          record.task_shard_index_artifact_id,
        ];
        const uniqueArtifacts = [...new Set(artifactIds.filter(Boolean))];
        const artifactLinks = uniqueArtifacts.map((artifactId) =>
          '<a href="' + dom.attr(RB.api.artifactDownloadUrl(
            data.experiment_id, artifactId
          )) + '" target="_blank" rel="noopener">' +
          dom.esc(dom.shortId(artifactId, 20)) + '</a>'
        ).join(' · ');
        const shardArtifactLinks = (record.task_shard_artifact_ids || []).map((artifactId) =>
          '<a href="' + dom.attr(RB.api.artifactDownloadUrl(
            record.task_shard_experiment_id, artifactId
          )) + '" target="_blank" rel="noopener">' +
          dom.esc(dom.shortId(artifactId, 20)) + '</a>'
        ).join(' · ');
        const detail = {
          configuration_id: record.configuration_id,
          upstream_configuration_ids: record.upstream_configuration_ids || {},
          execution_time_s: record.execution_time_s,
          timings: record.timings || {},
          metrics: record.metrics || {},
          task_shard_experiment_id: record.task_shard_experiment_id || null,
          execution_mode: record.execution_mode || 'legacy_or_unknown',
          task_shard_status: record.task_shard_status || null,
          task_shard_index_artifact_id: record.task_shard_index_artifact_id || null,
          task_shard_artifact_ids: record.task_shard_artifact_ids || [],
        };
        return '<details class="flow-trace-row">' +
          '<summary><strong>' + dom.esc(phase.label) + '</strong>' +
          '<span class="flow-trace-status">' + dom.esc(status) + '</span>' +
          '<small>' + dom.esc(timings.join(' · ') || (
            record.execution_time_s != null
              ? Number(record.execution_time_s).toFixed(3) + ' s'
              : 'Tempi non registrati'
          )) + '</small></summary>' +
          '<div class="flow-trace-artifacts"><b>Esecuzione</b> ' +
          (record.execution_mode === 'cohort_batch'
            ? '<span>Batch sull’intera coorte · metriche e vettori per domanda</span>'
            : record.task_shard_experiment_id
              ? '<code>' + dom.esc(record.task_shard_experiment_id) + '</code> · ' +
                dom.esc(record.task_shard_status || 'persistito') +
                ' · ' + String((record.task_shard_artifact_ids || []).length) + ' artefatti'
              : '<span class="flow-muted">Traccia legacy senza shard</span>') +
          '</div>' +
          (shardArtifactLinks
            ? '<div class="flow-trace-artifacts"><b>File shard</b> ' + shardArtifactLinks + '</div>'
            : '') +
          '<div class="flow-trace-artifacts"><b>Artefatti aggregati</b> ' +
          (artifactLinks || '<span class="flow-muted">Nessun riferimento</span>') +
          '</div><pre>' + dom.esc(JSON.stringify(detail, null, 2)) + '</pre></details>';
      }).join('');
      return '<div class="flow-trace-branch"><h4>' + dom.esc(label) +
        '</h4>' + rows + '</div>';
    };
    if (!primaryData && !secondaryData) return '';
    return '<section class="bench-panel flow-panel flow-execution-trace">' +
      '<div class="panel-head"><div><h3>Traccia completa della domanda</h3>' +
      '<p class="panel-sub">Passaggi realmente eseguiti, metriche per task, tempi, configurazioni upstream e riferimenti agli artefatti persistiti. Nessuna fase viene ricalcolata.</p></div>' +
      '<span class="mini-tag">TASK TRACE</span></div>' +
      branchMarkup(primaryData, 'Ramo 1') +
      (secondaryData ? branchMarkup(secondaryData, 'Ramo 2') : '') +
      '</section>';
  }

  function render(root, ctx, baseData, branches) {
    activeData = baseData;
    const primary = branches.primary || null;
    const secondary = branches.secondary || null;
    const primaryData = primary && primary.data ? primary.data : null;
    const secondaryData = secondary && secondary.data ? secondary.data : null;
    const tasks = baseData.tasks || [];
    const selectedTask = tasks.find((item) => item.task_id === baseData.selected_task_id) || tasks[0];
    const goldModels = primaryData && primaryData.gold_models
      ? primaryData.gold_models : (baseData.gold_models || []);
    const primarySequence = primary && primary.sequence;
    const secondarySequence = secondary && secondary.sequence;
    if (RB.charts && RB.charts.purgeRoot) RB.charts.purgeRoot(root);

    let html = '';
    html += dom.pageHeading({
      eyebrow: 'RAGBENCH / TRACE PER DOMANDA',
      title: 'Flusso end-to-end',
      description: 'Confronta due percorsi reali della pipeline. Ogni fase usa gli artifact e gli antenati effettivi della configurazione selezionata.',
      actions: '<span class="mini-tag">SOLO ARTEFATTI PERSISTITI</span>',
    });
    html += flowControls(baseData);
    html += '<div class="toolbar-chips flow-toolbar">' +
      '<span class="info-chip is-strong">' + dom.esc(baseData.experiment_id) + '</span>' +
      '<span class="info-chip">' + dom.esc(selectedTask ? dom.shortId(selectedTask.task_id, 16) : 'Nessuna domanda') + '</span>' +
      '<span class="info-chip">' + (primaryData && primaryData.phases.chunking
        ? primaryData.phases.chunking.chunks.length : 0) + ' chunk · ramo 1</span>' +
      (secondary ? '<span class="info-chip">' + (secondaryData && secondaryData.phases.chunking
        ? secondaryData.phases.chunking.chunks.length : 0) + ' chunk · ramo 2</span>' : '') +
      '<span class="info-chip">Gold: ' + dom.esc(goldModels.join(' / ') || 'non rilevato') + '</span></div>';
    if (!primarySequence) {
      html += '<div class="flow-partial-note">Nessuna sequenza persistita corrisponde alle configurazioni del ramo 1. Seleziona una combinazione effettivamente presente nel lineage.</div>';
    } else if (!primarySequence.complete) {
      html += '<div class="flow-partial-note">Il ramo 1 termina prima della generazione o non contiene tutte le fasi. Gli step non registrati restano vuoti.</div>';
    }
    if (secondary && !secondarySequence) {
      html += '<div class="flow-partial-note">Il ramo 2 non è stato trovato nel lineage: la combinazione selezionata non risulta eseguita con questi input.</div>';
    } else if (secondarySequence && !secondarySequence.complete) {
      html += '<div class="flow-partial-note">Il ramo 2 è parziale: le fasi non registrate non vengono ricostruite.</div>';
    }
    html += stepper(primary, secondary);
    html += corpusSection(baseData);
    html += executionTraceSection(primaryData, secondaryData);
    PHASES.forEach((phase) => {
      html += phaseComparisonHtml(baseData, phase, primary, secondary);
    });
    html += '<p class="flow-footnote">Le distanze embedding sono distanze coseno (1 − similarità coseno). Gli indici dei chunk restano quelli del chunking del singolo ramo, anche dopo il riordinamento.</p>';
    root.innerHTML = html;

    if (primaryData && primaryData.phases.embedding) {
      embeddingChart(root, primaryData.phases.embedding, '-primary');
    }
    if (secondaryData && secondaryData.phases.embedding &&
        (!primarySequence || !secondarySequence ||
         primarySequence.node_ids.embedding !== secondarySequence.node_ids.embedding)) {
      embeddingChart(root, secondaryData.phases.embedding, '-secondary');
    }

    root.querySelector('#flow-task-select').addEventListener('change', (event) => {
      const resolved = resolveBranches(baseData);
      const sequenceId = resolved.primary ? resolved.primary.id : baseData.selected_sequence_id;
      load(root, ctx, sequenceId, event.target.value);
    });
    root.querySelectorAll('[data-flow-selector]').forEach((select) => {
      select.addEventListener('change', (event) => {
        const phaseKey = event.target.dataset.flowPhase;
        const role = event.target.dataset.flowRole;
        if (!selectionState[role]) selectionState[role] = {};
        selectionState[role][phaseKey] = event.target.value || '';
        reloadBranches(root, ctx, baseData);
      });
    });
    root.querySelectorAll('[data-flow-scroll]').forEach((button) => {
      button.addEventListener('click', () => {
        const target = root.querySelector('#flow-phase-' + button.dataset.flowScroll);
        if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    });
  }

  async function loadBranches(root, ctx, baseData, token) {
    const resolved = resolveBranches(baseData);
    const loadBranch = async (sequence) => {
      if (!sequence) return {
        sequence: null,
        data: null,
        error: 'Nessun percorso persistito corrisponde alla combinazione selezionata.',
      };
      if (sequence.id === baseData.selected_sequence_id) {
        return { sequence, data: baseData, error: null };
      }
      try {
        const data = await RB.api.getFlow(
          baseData.experiment_id, sequence.id, baseData.selected_task_id
        );
        return data && data.available
          ? { sequence, data, error: null }
          : { sequence: null, data: null, error: (data && data.message) || 'Percorso non disponibile.' };
      } catch (error) {
        return {
          sequence: null,
          data: null,
          error: error && error.message ? error.message : String(error),
        };
      }
    };
    const primaryPromise = loadBranch(resolved.primary);
    const primary = await primaryPromise;
    let secondary = null;
    if (resolved.hasComparison) {
      secondary = resolved.secondary && primary.sequence &&
        resolved.secondary.id === primary.sequence.id
        ? primary
        : await loadBranch(resolved.secondary);
    }
    if (token !== requestToken) return;
    render(root, ctx, baseData, { primary, secondary });
  }

  async function reloadBranches(root, ctx, baseData) {
    const token = ++requestToken;
    root.setAttribute('aria-busy', 'true');
    try {
      await loadBranches(root, ctx, baseData, token);
    } finally {
      if (token === requestToken) root.removeAttribute('aria-busy');
    }
  }

  async function load(root, ctx, sequenceId, taskId) {
    const token = ++requestToken;
    root.setAttribute('aria-busy', 'true');
    const previous = activeData;
    try {
      const data = await RB.api.getFlow(ctx.experiment, sequenceId, taskId);
      if (token !== requestToken) return;
      if (!data.available) {
        root.innerHTML = dom.pageHeading({
          eyebrow: 'RAGBENCH / TRACE PER DOMANDA',
          title: 'Flusso end-to-end',
          description: data.message || 'Nessun percorso disponibile.',
        }) + '<section class="bench-panel"><div class="chart-empty">' +
          dom.esc(data.message || 'Non ci sono ancora artefatti per questa vista.') + '</div></section>';
        return;
      }
      if (!selectionState || selectionState.experimentId !== data.experiment_id) {
        selectionState = initialSelectionState(data);
      }
      activeData = data;
      await loadBranches(root, ctx, data, token);
    } catch (error) {
      if (token !== requestToken) return;
      const message = error && error.message ? error.message : String(error);
      dom.toast('Flusso non caricato: ' + message, 'danger');
      if (!previous) {
        root.innerHTML = '<section class="bench-panel"><div class="chart-empty">' +
          dom.esc(message) + '</div></section>';
      }
    } finally {
      if (token === requestToken) root.removeAttribute('aria-busy');
    }
  }

  RB.pages.flow = async function renderFlowPage(root, ctx) {
    activeData = null;
    selectionState = null;
    await load(
      root,
      ctx,
      ctx.params.sequence_id || null,
      ctx.params.task_id || null,
    );
  };
})();