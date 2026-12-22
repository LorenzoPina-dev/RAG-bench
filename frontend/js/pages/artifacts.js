/* Artifacts · 08 / Output */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  const PHASE_LABELS = {
    chunking: 'Chunking',
    embedding: 'Embedding',
    query_processing: 'Query Processing',
    retrieval: 'Retrieval',
    reranking: 'Reranking',
    prompting: 'Generation',
    context: 'Context',
    evaluation: 'Evaluation',
  };

  const view = {
    q: '',
    selectedId: null,
  };

  function phaseLabel(phase) {
    return PHASE_LABELS[phase] || String(phase || '—').replace(/_/g, ' ');
  }

  function experimentShort(id) {
    if (!id) return '—';
    const base = String(id).split('__')[0];
    const tail = base.split('_').pop();
    return `EXP-${dom.shortId(tail, 8)}`;
  }

  function artifactLabel(row) {
    return String(row.artifact || row.artifact_id || 'artefatto');
  }

  function formatPreview(detail) {
    if (!detail) return '';
    if (Array.isArray(detail.preview_records) && detail.preview_records.length) {
      try {
        const text = JSON.stringify(detail.preview_records, null, 2);
        return text.length > 3000 ? text.slice(0, 3000) + '\n…' : text;
      } catch (_error) {
        return String(detail.preview_records);
      }
    }
    if (detail.preview_text) {
      const text = String(detail.preview_text);
      return text.length > 3000 ? text.slice(0, 3000) + '\n…' : text;
    }
    return 'Nessuna anteprima testuale disponibile per questo formato.';
  }

  function detailLoading(row) {
    return `<div class="artifact-detail">
      <div class="mini-tag">${dom.esc(phaseLabel(row.phase).toUpperCase())} · ${dom.esc(String(row.format || '').toUpperCase())}</div>
      <p class="panel-sub">Caricamento anteprima…</p>
      <div class="skeleton-line skeleton-sub"></div>
      <div class="skeleton-panel"></div>
    </div>`;
  }

  function detailHtml(row, detail, experimentId) {
    const format = String(detail.artifact.format || row.format || 'FILE').toUpperCase();
    const downloadHref = RB.api.artifactDownloadUrl(experimentId, row.artifact_id);
    const preview = formatPreview(detail);
    const filename = detail.artifact.name || row.artifact || 'artifact';
    return `<div class="artifact-detail">
      <div class="mini-tag">${dom.esc(phaseLabel(row.phase).toUpperCase())} · ${dom.esc(format)}</div>
      <h3>${dom.esc(filename)}</h3>
      <p class="panel-sub">${dom.esc(row.experiment_id || experimentId)} · ${dom.esc(row.configuration_id ? dom.shortId(row.configuration_id, 14) : 'config n/d')}${row.task_id ? ' · domanda ' + dom.esc(row.task_id) : ''}</p>
      <div class="artifact-preview">
        <div class="artifact-preview-text">${dom.esc(preview)}</div>
      </div>
      <div class="artifact-meta-grid">
        <div class="artifact-meta-box"><span>Formato</span><strong>${dom.esc(format)}</strong></div>
        <div class="artifact-meta-box"><span>Dimensione</span><strong>${dom.esc(dom.fmtBytes(detail.size_bytes))}</strong></div>
      </div>
      <div class="artifact-meta-grid">
        <div class="artifact-meta-box"><span>Record</span><strong>${detail.artifact.records != null ? dom.fmtInt(detail.artifact.records) : '—'}</strong></div>
        <div class="artifact-meta-box"><span>Fase</span><strong>${dom.esc(phaseLabel(detail.artifact.phase || row.phase))}</strong></div>
      </div>
      <a class="btn btn-primary btn-block btn-download" href="${dom.attr(downloadHref)}" download>${dom.icon('download', 'btn-icon')} Scarica ${dom.esc(format)}</a>
      <p class="download-note">Download servito dall’API locale dal file Parquet/JSON persistito.</p>
      <p class="artifact-id-line" title="${dom.attr(row.artifact_id || '')}">ID: ${dom.esc(row.artifact_id || '—')}</p>
    </div>`;
  }

  function emptySearchHtml(q, experimentId) {
    return `<section class="bench-panel artifact-empty-panel">
      ${dom.emptyState(
        'Nessun artefatto trovato',
        `La ricerca “${q}” non corrisponde a nessun output in ${experimentShort(experimentId)}.`,
        `<button type="button" class="btn btn-primary" id="artifact-empty-clear">Cancella ricerca</button>`
      )}
    </section>`;
  }

  function catalogHtml(rows, selectedId) {
    return `<div class="table-wrap">
      <table class="data-table artifact-table">
        <thead><tr><th>Artefatto</th><th>Tipo</th><th>Run</th><th>Domanda</th><th>Formato</th><th>Record</th></tr></thead>
        <tbody>
          ${rows.map((row) => {
            const active = row.artifact_id === selectedId || (selectedId && String(row.artifact_id || '').startsWith(selectedId));
            return `<tr class="clickable-row${active ? ' is-selected' : ''}" data-artifact-id="${dom.attr(row.artifact_id)}">
              <td><strong class="ellipsis-cell" title="${dom.attr(row.artifact || '')}">${dom.esc(artifactLabel(row))}</strong></td>
              <td>${dom.esc(phaseLabel(row.phase))} · ${dom.esc(String(row.artifact || '').replace(/_.*$/, ''))}</td>
              <td>
                ${dom.esc(experimentShort(row.experiment_id))}
                ${row.store_kind === 'task_shard' ? '<small class="row-sub">Shard domanda</small>' : ''}
              </td>
              <td>${row.task_id ? dom.esc(row.task_id) : '—'}</td>
              <td>${dom.esc(String(row.format || '—').toUpperCase())}</td>
              <td>${row.records != null ? dom.fmtInt(row.records) + ' record' : '—'}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    </div>`;
  }

  let tokens = 0;
  let currentRoot = null;
  let currentCtx = null;
  let currentRows = [];
  let currentDetail = null;

  async function selectArtifact(artifactId) {
    const root = currentRoot;
    if (!root) return;
    const row = currentRows.find((item) => item.artifact_id === artifactId);
    if (!row) return;
    view.selectedId = artifactId;
    currentDetail = null;
    root.querySelectorAll('.artifact-table tbody tr').forEach((tr) => {
      tr.classList.toggle('is-selected', tr.dataset.artifactId === artifactId);
    });
    const detailHost = root.querySelector('#artifact-detail-host');
    if (detailHost) detailHost.innerHTML = detailLoading(row);
    const token = ++tokens;
    try {
      const detail = await RB.api.getArtifact(currentCtx.experiment, artifactId);
      if (token !== tokens) return;
      const latestRow = currentRows.find((item) => item.artifact_id === artifactId) || row;
      currentDetail = detail;
      const host = root.querySelector('#artifact-detail-host');
      if (host) host.innerHTML = detailHtml(latestRow, detail, currentCtx.experiment);
    } catch (error) {
      if (token !== tokens) return;
      const host = root.querySelector('#artifact-detail-host');
      if (host) host.innerHTML = `<div class="artifact-detail">${dom.emptyState('Anteprima non disponibile', error.message || String(error))}</div>`;
    }
  }

  function bindRows(root, data) {
    root.querySelectorAll('[data-artifact-id]').forEach((tr) => {
      tr.addEventListener('click', () => selectArtifact(tr.dataset.artifactId));
    });
    const clear = root.querySelector('#artifact-empty-clear');
    if (clear) clear.addEventListener('click', () => {
      view.q = '';
      const input = root.querySelector('#artifact-search');
      if (input) input.value = '';
      refreshResults('');
    });
  }

  function updateResultMeta(root, data) {
    const experimentId = data.experiment_id || currentCtx.experiment;
    const chips = root.querySelector('#artifact-result-chips');
    if (chips) {
      chips.innerHTML = `<span class="info-chip is-strong">${dom.esc(experimentShort(experimentId))}</span><span class="info-chip">${data.total != null ? data.total : (data.rows || []).length} risultati</span>`;
    }
    const clearBtn = root.querySelector('#artifact-clear-search');
    if (clearBtn) clearBtn.style.display = view.q ? '' : 'none';
    const input = root.querySelector('#artifact-search');
    if (input && input.value !== view.q) input.value = view.q;
  }

  function renderResults(data) {
    const root = currentRoot;
    if (!root) return;
    currentRows = data.rows || [];
    const experimentId = data.experiment_id || currentCtx.experiment;
    const body = root.querySelector('#artifact-body');
    const related = root.querySelector('#artifact-related');
    updateResultMeta(root, data);

    if (!currentRows.length) {
      view.selectedId = null;
      currentDetail = null;
      if (body) {
        body.className = 'artifact-body is-empty';
        body.innerHTML = view.q
          ? emptySearchHtml(view.q, experimentId)
          : `<section class="bench-panel artifact-empty-panel">${dom.emptyState(
              'Nessun artefatto persistito',
              'Lo snapshot dell’esperimento non contiene output nei manifest.',
              `<button type="button" class="btn btn-secondary" id="artifact-empty-clear">Ricontrolla</button>`
            )}</section>`;
      }
      if (related) related.style.display = 'none';
      bindRows(root, data);
      return;
    }

    if (!view.selectedId || !currentRows.some((row) => row.artifact_id === view.selectedId)) {
      view.selectedId = currentRows[0].artifact_id;
    }
    if (body) {
      body.className = 'artifact-body';
      body.innerHTML = `
        <section class="bench-panel catalog-panel">
          <div class="panel-head">
            <div>
              <h3>Catalogo</h3>
              <p class="panel-sub">Output disponibili nello snapshot · ${currentRows.length} artefatti univoci</p>
            </div>
          </div>
          ${catalogHtml(currentRows, view.selectedId)}
        </section>
        <aside class="bench-panel artifact-detail-panel" id="artifact-detail-host"></aside>`;
    }
    if (related) related.style.display = '';
    bindRows(root, data);
    selectArtifact(view.selectedId);
  }

  async function refreshResults(q) {
    const root = currentRoot;
    if (!root || !currentCtx) return;
    const token = ++tokens;
    try {
      const data = await RB.api.getArtifacts(currentCtx.experiment, q.trim());
      if (token !== tokens) return;
      renderResults(data);
    } catch (error) {
      dom.toast(error.message || String(error), 'danger');
    }
  }

  RB.pages.artifacts = async function renderArtifacts(root, ctx) {
    currentRoot = root;
    currentCtx = ctx;
    view.q = ctx.params.q || view.q || '';
    tokens += 1;
    const data = await RB.api.getArtifacts(ctx.experiment, view.q);
    currentRows = data.rows || [];
    const experimentId = data.experiment_id || ctx.experiment;

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '08 / OUTPUT',
        title: 'Artifacts',
        description: 'Cerca documenti derivati, tracce e report già generati.',
        actions: `${dom.arrowButton('Vedi lineage', 'type="button" id="artifacts-open-lineage"', 'btn btn-secondary')}`,
      })}

      <div class="artifact-search-row">
        <div class="search-input-wrap">
          ${dom.icon('search', 'search-icon')}
          <input id="artifact-search" class="artifact-search" type="search" autocomplete="off" placeholder="Cerca per ID, nome o run" value="${dom.attr(view.q)}">
        </div>
        <button type="button" class="btn btn-secondary" id="artifact-clear-search" style="${view.q ? '' : 'display:none'}">× Cancella ricerca</button>
        <button type="button" class="btn btn-secondary" id="artifact-sample-search">Prova ricerca “index-v9”</button>
        <div class="artifact-result-chips" id="artifact-result-chips"></div>
      </div>

      <div id="artifact-body" class="artifact-body"></div>

      <section class="bench-panel related-artifacts" id="artifact-related">
        <h3>Artefatti correlati</h3>
        <p class="panel-sub">Traccia documenti, chunk, ranking e output a partire dall’artefatto selezionato.</p>
        <div class="related-actions">
          <button type="button" class="btn btn-secondary" id="artifacts-related-lineage">Apri lineage ${dom.icon('arrowRight', 'btn-arrow')}</button>
          <button type="button" class="btn btn-secondary" id="artifacts-related-explorer">Esplora chunk e ranking ${dom.icon('arrowRight', 'btn-arrow')}</button>
        </div>
      </section>`;

    root.querySelector('#artifacts-open-lineage').addEventListener('click', () => dom.navigate('lineage'));
    root.querySelector('#artifacts-related-lineage').addEventListener('click', () => dom.navigate('lineage'));
    root.querySelector('#artifacts-related-explorer').addEventListener('click', () => dom.navigate('explorer'));

    const input = root.querySelector('#artifact-search');
    const runSearch = dom.debounce((value) => {
      view.q = value;
      refreshResults(value);
    }, 220);
    input.addEventListener('input', () => {
      view.q = input.value;
      updateResultMeta(root, data);
      runSearch(input.value);
    });
    input.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') {
        view.q = input.value;
        refreshResults(input.value);
      }
    });
    const clearBtn = root.querySelector('#artifact-clear-search');
    clearBtn.addEventListener('click', () => {
      view.q = '';
      input.value = '';
      refreshResults('');
      input.focus();
    });
    root.querySelector('#artifact-sample-search').addEventListener('click', () => {
      view.q = 'index-v9';
      input.value = 'index-v9';
      refreshResults('index-v9');
    });

    updateResultMeta(root, data);
    renderResults(data);
  };
})();
