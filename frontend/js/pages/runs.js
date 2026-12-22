/* Runs & Execution · 07 / Operazioni */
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
    dataset: 'Dataset',
  };

  const view = {
    errorsOnly: false,
    pollTimer: null,
  };

  function stopPolling() {
    if (view.pollTimer) {
      clearTimeout(view.pollTimer);
      view.pollTimer = null;
    }
  }

  function phaseMetricsTable(phaseMetrics) {
    if (!phaseMetrics || !phaseMetrics.length) {
      return '<div class="chart-empty">Nessuna fase avviata per questo esperimento.</div>';
    }
    return `<div class="table-wrap">
      <table class="data-table runs-table">
        <thead><tr><th>Fase</th><th>Stato</th><th>Progresso</th><th>Migliore config</th><th>Metrica</th><th>Valore</th><th>Tempo</th></tr></thead>
        <tbody>
          ${phaseMetrics.map((pm) => {
            const st = dom.statusClass(pm.status);
            const score = pm.best_score != null ? dom.fmtNum(pm.best_score, 4) : '—';
            const bestCfg = pm.best_config ? dom.compactConfig(pm.best_config) : '—';
            const elapsed = pm.elapsed_s != null ? `${dom.fmtNum(pm.elapsed_s, 1)} s` : '—';
            return `<tr>
              <td><strong>${dom.esc(pm.label || phaseLabel(pm.phase))}</strong></td>
              <td>${dom.statusBadge(st, dom.statusLabel(pm.status))}</td>
              <td>${pm.total ? `${pm.completed}/${pm.total}` : '—'}</td>
              <td title="${dom.attr(pm.best_config || '')}">${dom.esc(bestCfg)}</td>
              <td>${dom.esc(pm.metric_label || '—')}</td>
              <td><strong>${dom.esc(score)}</strong></td>
              <td>${dom.esc(elapsed)}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    </div>`;
  }

  function phaseLabel(phase) {
    return PHASE_LABELS[phase] || String(phase || '—').replace(/_/g, ' ');
  }

  function experimentShort(id) {
    if (!id) return '—';
    const tail = String(id).split('_').pop();
    return `EXP-${dom.shortId(tail, 8)}`;
  }

  function splitLabel(ctx, experimentId) {
    const experiment = (ctx.context.experiments || []).find((item) => item.experiment_id === experimentId);
    if (!experiment) return 'Validation';
    return { exploration: 'Train', comparison: 'Validation', confirmation: 'Test' }[experiment.split_role] || experiment.split_role || 'Validation';
  }

  function rowTime(row) {
    if (row.elapsed_s != null) {
      const seconds = Number(row.elapsed_s);
      const m = Math.floor(seconds / 60);
      const s = Math.round(seconds % 60);
      return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }
    return '—';
  }

  function queueTable(rows, phaseFilter) {
    if (!rows.length) {
      return dom.emptyState(
        'Nessun run da mostrare',
        view.errorsOnly
          ? 'Nessuna riga di progresso in errore nello snapshot corrente.'
          : 'Lo snapshot non contiene righe di progresso per questo esperimento.',
        view.errorsOnly ? `<button type="button" class="btn btn-secondary" id="runs-clear-filter">Rimuovi filtro</button>` : ''
      );
    }
    const visible = rows.slice(0, 8);
    return `<div class="table-wrap">
      <table class="data-table runs-table">
        <thead><tr><th>Run ID</th><th>Fase</th><th>Config.</th><th>Stato</th><th>Progress</th><th>Tempo</th><th>Token</th><th>Costo</th></tr></thead>
        <tbody>
          ${visible.map((row, index) => {
            const status = dom.statusClass(row.status);
            const branch = row.branch === 'root' || !row.branch ? 'root' : dom.compactConfig(row.branch);
            const configs = String(row.configurations || '')
              .split(',')
              .map((item) => item.trim())
              .filter(Boolean)
              .slice(0, 2)
              .map((item) => dom.compactConfig(item))
              .join(', ');
            const failed = status === 'failed';
            const fromPhase = phaseFilter && row.phase === phaseFilter;
            return `<tr class="run-row${failed ? ' is-failed-row' : ''}${fromPhase ? ' is-selected' : ''}"${failed ? ` data-run-detail="1" data-phase="${dom.attr(row.phase)}"` : ''} title="${failed ? 'Apri dettaglio errore' : ''}">
              <td><strong>${dom.esc(branch)}</strong><small class="row-sub">${dom.esc(experimentShort(row.experiment))}</small></td>
              <td>${dom.esc(phaseLabel(row.phase))}</td>
              <td title="${dom.attr(row.configurations || '')}">${dom.esc(configs || '—')}</td>
              <td>${dom.statusBadge(status, dom.statusLabel(row.status))}</td>
              <td>${dom.fmtPct(row.percent, 0)}${row.total ? ` <span class="cell-sub">(${row.completed}/${row.total})</span>` : ''}</td>
              <td>${dom.esc(rowTime(row))}</td>
              <td>${row.tokens != null ? dom.fmtInt(row.tokens) : '—'}</td>
              <td>${row.cost != null ? '€ ' + dom.fmtNum(row.cost, 2) : '—'}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    </div>`;
  }

  function logPanel(logs, titleSub) {
    const recent = (logs || []).slice(0, 8);
    return `<section class="bench-panel log-panel">
      <div class="panel-head">
        <div>
          <h3>Log live · ${dom.esc(titleSub)}</h3>
          <p class="panel-sub">Ultimi eventi registrati nello snapshot</p>
        </div>
      </div>
      ${recent.length ? `<div class="log-console">
        ${recent.map((entry) => `<div class="log-line">
          <span class="log-time">${dom.esc(entry.time || dom.fmtTime(entry.timestamp))}</span>
          <span class="log-level log-level-${dom.esc(String(entry.level || 'info').toLowerCase())}">${dom.esc(entry.level || 'INFO')}</span>
          <span class="log-message">${dom.esc(entry.message || '')}</span>
        </div>`).join('')}
      </div>` : `<div class="chart-empty">Nessun evento persistito nello snapshot.</div>`}
    </section>`;
  }

  function resourcesPanel(data, ctx, runSummary) {
    const resources = data.resources;
    const r = Array.isArray(resources) ? resources[0] : resources;
    const cpu = r && (r.cpu_percent != null ? `${dom.fmtNum(r.cpu_percent, 1)}%` : r.cpu_percent) || (r && r.cpu_vcpu) || (r && r.cpu) || null;
    const memory = r && (r.memory_gb != null ? `${dom.fmtNum(r.memory_gb, 1)} GB` : r.memory_percent != null ? `${dom.fmtNum(r.memory_percent, 1)}%` : r.memory) || null;
    const experimentId = data.experiment_id || ctx.experiment;
    const summary = runSummary || {};
    return `<section class="bench-panel resources-panel">
      <h3>Risorse · ${dom.esc(experimentShort(experimentId))}</h3>
      <p class="panel-sub">${resources ? 'Valori reali registrati nello snapshot' : 'Misure di risorsa non persistite nello snapshot'}</p>
      <div class="resource-grid">
        <div class="resource-box"><span>CPU</span><strong>${dom.esc(cpu || '—')}</strong></div>
        <div class="resource-box"><span>Memoria</span><strong>${dom.esc(memory || '—')}</strong></div>
      </div>
      <div class="resource-meta">${dom.esc(summary.status ? 'Stato esperimento: ' + dom.statusLabel(summary.status) : '')}${summary.nodes != null ? ` · ${summary.nodes} nodi` : ''}${summary.stores != null ? ` · ${summary.stores} store` : ''}</div>
      <button type="button" class="btn btn-secondary btn-block" id="runs-open-lineage">Esplora dipendenze ${dom.icon('arrowRight', 'btn-arrow')}</button>
    </section>`;
  }

  function formatDuration(seconds) {
    if (seconds == null || !Number.isFinite(Number(seconds))) return '—';
    const value = Math.max(0, Math.round(Number(seconds)));
    const hours = Math.floor(value / 3600);
    const minutes = Math.floor((value % 3600) / 60);
    const remainder = value % 60;
    if (hours) return `${hours}h ${String(minutes).padStart(2, '0')}m`;
    if (minutes) return `${minutes}m ${String(remainder).padStart(2, '0')}s`;
    return `${remainder}s`;
  }

  function questionProgressPanel(rows) {
    if (!rows || !rows.length) return '';
    const ordered = [...rows].sort((a, b) =>
      Number(b.status === 'running') - Number(a.status === 'running') ||
      String(a.phase || '').localeCompare(String(b.phase || '')) ||
      String(a.branch || '').localeCompare(String(b.branch || ''))
    );
    return `<section class="bench-panel">
      <div class="panel-head">
        <div>
          <h3>Progressione domande</h3>
          <p class="panel-sub">Avanzamento sequenziale per fase e ramo · velocità calcolata sulle domande completate.</p>
        </div>
        <span class="soft-tag">${ordered.some((item) => item.status === 'running') ? 'Live · 2s' : 'Snapshot'}</span>
      </div>
      <div class="bench-kpi-grid overview-kpis">
        ${ordered.map((item) => {
          const status = dom.statusClass(item.status || 'pending');
          const total = Number(item.total || 0);
          const completed = Number(item.completed || 0);
          const failed = Number(item.failed || 0);
          const skipped = Number(item.skipped || 0);
          const rate = Number(item.questions_per_minute || 0);
          const average = item.avg_seconds_per_question != null
            ? `${dom.fmtNum(item.avg_seconds_per_question, 1)} s/domanda`
            : 'Media in calcolo';
          const current = item.current_task_id
            ? `Domanda ${item.current_question_number || '—'}/${total}`
            : `${dom.fmtInt(completed)} / ${dom.fmtInt(total)} completate`;
          const eta = item.eta_seconds != null
            ? formatDuration(item.eta_seconds)
            : 'In calcolo';
          const branch = item.branch && item.branch !== 'root'
            ? dom.compactConfig(item.branch)
            : 'root';
          const currentTask = item.current_task_id
            ? `In elaborazione: ${dom.compactConfig(item.current_task_id)}${item.current_question_elapsed_s != null ? ` · da ${formatDuration(item.current_question_elapsed_s)}` : ''}`
            : item.stage === 'preparing_inputs'
              ? 'Caricamento iniziale di chunk, query ed embedding della coorte'
              : item.stage === 'processing_questions'
                ? 'Preparazione della prossima domanda'
                : item.status === 'failed'
                  ? 'Preparazione o elaborazione interrotta'
                  : 'Nessuna domanda attualmente in esecuzione';
          return `<div class="bench-kpi-card overview-kpi">
            <div class="bench-kpi-label">${dom.esc(phaseLabel(item.phase))} · ${dom.esc(branch)}</div>
            <div class="bench-kpi-value">${dom.esc(current)}</div>
            <div class="bench-kpi-foot">${dom.statusBadge(status, dom.statusLabel(item.status || 'pending'))} · ${failed} fallite · ${skipped} saltate</div>
            <div class="bench-progress-track"><div class="bench-progress-fill" style="width:${Math.max(0, Math.min(100, Number(item.percent || 0)))}%"></div></div>
            <div class="bench-kpi-foot">${dom.fmtPct(item.percent, 0)} · ${dom.fmtNum(rate, 2)} domande/min · ${dom.esc(average)}</div>
            <div class="bench-kpi-foot">Trascorso ${dom.esc(formatDuration(item.elapsed_s))} · ETA ${dom.esc(eta)}</div>
            <div class="bench-kpi-foot">${item.preparation_elapsed_s != null ? `Preparazione iniziale: ${formatDuration(item.preparation_elapsed_s)}` : item.stage === 'preparing_inputs' ? 'Preparazione iniziale in corso…' : ''}</div>
            <div class="bench-kpi-foot" title="${dom.attr(item.current_task_id || '')}">${dom.esc(currentTask)}</div>
          </div>`;
        }).join('')}
      </div>
    </section>`;
  }

  function taskShardTable(rows) {
    if (!rows || !rows.length) {
      return '<div class="chart-empty">Nessun task-shard registrato per le fasi correnti.</div>';
    }
    const ordered = [...rows].sort((a, b) =>
      String(a.phase || '').localeCompare(String(b.phase || '')) ||
      String(a.branch || '').localeCompare(String(b.branch || ''))
    );
    return `<div class="table-wrap">
      <table class="data-table runs-table">
        <thead><tr><th>Fase</th><th>Prerequisito</th><th>Stato</th><th>Domande persistite</th><th>Aggregazione</th><th>Fallite</th><th>Saltate</th><th>Avanzamento</th></tr></thead>
        <tbody>${ordered.map((row) => {
          const status = dom.statusClass(row.status || 'pending');
          const completed = Number(row.completed || 0);
          const total = Number(row.total || 0);
          const failed = Number(row.failed || 0);
          const skipped = Number(row.skipped || 0);
          const aggregated = Number(row.aggregated || 0);
          return `<tr>
            <td><strong>${dom.esc(phaseLabel(row.phase))}</strong></td>
            <td title="${dom.attr(row.branch || 'root')}">${dom.esc(row.branch && row.branch !== 'root' ? dom.compactConfig(row.branch) : 'root')}</td>
            <td>${dom.statusBadge(status, dom.statusLabel(row.status || 'pending'))}</td>
            <td>${dom.fmtInt(completed)}/${dom.fmtInt(total)}</td>
            <td>${dom.fmtInt(aggregated)}</td>
            <td>${failed ? '<strong>' + dom.fmtInt(failed) + '</strong>' : '0'}</td>
            <td>${skipped ? dom.fmtInt(skipped) : '0'}</td>
            <td><div class="bench-progress-track"><div class="bench-progress-fill" style="width:${Math.max(0, Math.min(100, Number(row.percent || 0)))}%"></div></div><small>${dom.fmtPct(row.percent, 0)}</small></td>
          </tr>`;
        }).join('')}</tbody>
      </table>
    </div>`;
  }

  function renderList(root, ctx, data) {
    const rowsAll = data.progress_rows || [];
    const filtered = (view.errorsOnly ? rowsAll.filter((row) => row.status === 'failed') : rowsAll).slice();
    const counts = {
      running: rowsAll.filter((row) => row.status === 'running').length,
      pending: rowsAll.filter((row) => row.status === 'pending').length,
      completed: rowsAll.filter((row) => row.status === 'completed').length,
      failed: rowsAll.filter((row) => row.status === 'failed').length,
    };
    const experimentId = data.experiment_id || ctx.experiment;
    const runSummary = (data.runs || []).find((run) => run.experiment_id === experimentId);
    const taskShardRows = data.task_shards || (runSummary && runSummary.task_shards) || [];
    const questionProgressRows = data.question_progress || [];
    const questionProgressActive = questionProgressRows.some((item) => item.status === 'running');
    const phaseFilter = ctx.params.phase || null;
    if (phaseFilter) {
      const sorted = [...filtered].sort((a, b) => (a.phase === phaseFilter ? -1 : 0) - (b.phase === phaseFilter ? -1 : 0));
      filtered.length = 0;
      filtered.push(...sorted);
    }
    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '07 / OPERAZIONI',
        title: 'Avanzamento',
        description: 'Monitora le configurazioni in esecuzione, gli errori e i risultati parziali.',
        actions: `<button type="button" class="btn btn-primary" id="runs-new-experiment">${dom.icon('plus', 'btn-icon')} Nuovo esperimento</button>`,
      })}
      <div class="toolbar-chips">
        <span class="info-chip is-strong">${dom.esc(experimentShort(experimentId))}</span>
        <span class="info-chip">${dom.esc(splitLabel(ctx, experimentId))}</span>
        <button type="button" class="chip-btn${view.errorsOnly ? ' is-active' : ''}" id="runs-toggle-errors">${dom.icon('warning', 'inline-icon')} ${view.errorsOnly ? 'Solo errori · Rimuovi filtro' : 'Filtra per errore'}</button>
        <span class="toolbar-meta">${rowsAll.length} righe di progresso · ${data.logs ? data.logs.length : 0} eventi</span>
      </div>

      <div class="runs-kpi-grid">
        <div class="bench-kpi-card run-stat running"><div class="run-stat-label">${dom.icon('arrowRight', 'inline-icon')} In corso</div><div class="run-stat-value">${dom.fmtInt(counts.running)}</div></div>
        <div class="bench-kpi-card run-stat pending"><div class="run-stat-label">○ In coda</div><div class="run-stat-value">${dom.fmtInt(counts.pending)}</div></div>
        <div class="bench-kpi-card run-stat completed"><div class="run-stat-label">✓ Completati</div><div class="run-stat-value">${dom.fmtInt(counts.completed)}</div></div>
        <div class="bench-kpi-card run-stat failed"><div class="run-stat-label">! Errore</div><div class="run-stat-value">${dom.fmtInt(counts.failed)}</div></div>
      </div>

      <section class="bench-panel">
        <div class="panel-head">
          <div>
            <h3>Stato e Metriche per Fase ${data.active || counts.running > 0 || questionProgressActive ? '<span class="live-dot" title="Aggiornamento live"></span>' : ''}</h3>
            <p class="panel-sub">Avanzamento e miglior punteggio ottenuto per ogni fase del run</p>
          </div>
          <span class="soft-tag">${data.active || counts.running > 0 || questionProgressActive ? 'Live · 2s' : 'Snapshot'}</span>
        </div>
        ${phaseMetricsTable(data.phase_metrics || [])}
      </section>

      ${questionProgressPanel(questionProgressRows)}

      <section class="bench-panel">
        <div class="panel-head">
          <div>
            <h3>Task-shard per domanda</h3>
            <p class="panel-sub">Stato delle esecuzioni isolate per domanda e ramo prerequisite; l'aggregazione avviene solo a fine livello.</p>
          </div>
          <span class="soft-tag">${dom.fmtInt(taskShardRows.reduce((sum, item) => sum + Number(item.total || 0), 0))} shard</span>
        </div>
        ${taskShardTable(view.errorsOnly
          ? taskShardRows.filter((item) => item.status === 'failed' || Number(item.failed || 0) > 0)
          : taskShardRows)}
      </section>

      <section class="bench-panel">
        <div class="panel-head">
          <div>
            <h3>Coda dei run</h3>
            <p class="panel-sub">Ultimi 8 ambiti di esecuzione dell’esperimento · i campi senza rilevazioni restano vuoti</p>
          </div>
          <span class="soft-tag">${dom.esc(experimentShort(experimentId))}</span>
        </div>
        ${queueTable(filtered, phaseFilter)}
      </section>

      <div class="bench-progress-bottom">
        ${logPanel(data.logs, experimentShort(experimentId))}
        ${resourcesPanel(data, ctx, runSummary)}
      </div>`;

    root.querySelector('#runs-new-experiment').addEventListener('click', () => dom.navigate('studio'));
    root.querySelector('#runs-toggle-errors').addEventListener('click', () => {
      view.errorsOnly = !view.errorsOnly;
      renderList(root, ctx, data);
    });
    root.querySelector('#runs-open-lineage').addEventListener('click', () => dom.navigate('lineage'));
    const clear = root.querySelector('#runs-clear-filter');
    if (clear) clear.addEventListener('click', () => {
      view.errorsOnly = false;
      renderList(root, ctx, data);
    });
    root.querySelectorAll('[data-run-detail]').forEach((row) => {
      row.addEventListener('click', () => dom.navigate('runs/detail', { phase: row.dataset.phase || '' }));
    });
  }

  function detailMarkup(root, ctx, lineage, runs) {
    const nodes = lineage.nodes || [];
    const failedNodes = nodes.filter((node) => node.status === 'failed');
    const preferredPhase = ctx.params.phase || null;
    const preferredId = ctx.params.node_id || null;
    const node = nodes.find((item) => item.node_id === preferredId)
      || failedNodes.find((item) => item.phase === preferredPhase)
      || failedNodes[0]
      || null;
    const experimentId = lineage.experiment_id || ctx.experiment;
    const shortExp = experimentShort(experimentId);
    const logs = (runs.logs || []).filter((entry) => !node || entry.configuration_id === node.configuration_id || entry.phase === node.phase);
    const split = splitLabel(ctx, experimentId);

    if (!node) {
      root.innerHTML = `
        ${dom.pageHeading({
          eyebrow: '07 / OPERAZIONI',
          title: 'Dettaglio errore',
          description: 'Analizza la causa del blocco e consulta gli output salvati.',
          actions: `<button type="button" class="btn btn-secondary" id="runs-detail-back">${dom.icon('arrowLeft', 'btn-icon')} Tutti i run</button>`,
        })}
        <section class="bench-panel">${dom.emptyState('Nessun errore registrato', 'Lo snapshot selezionato non contiene nodi in errore.', `<button type="button" class="btn btn-secondary" id="runs-detail-back-2">Torna ai run</button>`)}</section>`;
      root.querySelector('#runs-detail-back').addEventListener('click', () => dom.navigate('runs'));
      root.querySelector('#runs-detail-back-2').addEventListener('click', () => dom.navigate('runs'));
      return;
    }

    const events = Array.isArray(node.events) ? node.events : [];
    const started = node.started_at ? new Date(node.started_at).getTime() : null;
    const completed = node.completed_at ? new Date(node.completed_at).getTime() : (events.length ? new Date(events[events.length - 1].timestamp).getTime() : null);
    const durationS = started != null && completed != null && !Number.isNaN(started) && !Number.isNaN(completed) ? Math.max(0, (completed - started) / 1000) : null;
    const reason = node.skip_reason || 'Errore di esecuzione';
    const configEntries = Object.entries(node.configuration || {});
    const logEntries = logs.length
      ? logs
      : events.map((event) => ({
          time: dom.fmtTime(event.timestamp),
          level: event.status === 'failed' ? 'ERROR' : event.status === 'skipped' ? 'WARN' : 'INFO',
          message: event.failure_reason || `${phaseLabel(node.phase)} · ${event.status}`,
        }));

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '07 / OPERAZIONI',
        title: `${dom.compactConfig(node.configuration_id || '')} · Dettaglio errore`,
        description: 'Analizza la causa del blocco e consulta gli output salvati.',
        actions: `<button type="button" class="btn btn-secondary" id="runs-detail-back">${dom.icon('arrowLeft', 'btn-icon')} Tutti i run</button>`,
      })}
      <div class="toolbar-chips">
        <span class="info-chip is-strong">${dom.esc(shortExp)}</span>
        <span class="info-chip">${dom.esc(split)}</span>
        <button type="button" class="chip-btn is-active" id="runs-detail-clear">! Solo errori · Rimuovi filtro</button>
        <span class="toolbar-meta">${dom.esc(phaseLabel(node.phase))} · ${dom.esc(node.configuration_id || '')}</span>
      </div>

      <section class="error-banner">
        <div class="error-kicker">${dom.icon('warning', 'inline-icon')} ERRORE REGISTRATO · ${dom.esc(phaseLabel(node.phase).toUpperCase())}</div>
        <h3>${dom.esc(reason.split('\n')[0])}</h3>
        <p>${dom.esc(configEntries.length ? Object.entries(node.configuration || {}).map(([k, v]) => `${k}=${dom.formatAny(v)}`).join(' · ') : 'Nessun parametro aggiuntivo registrato per il nodo.')}</p>
      </section>

      <div class="bench-kpi-grid overview-kpis">
        <div class="bench-kpi-card overview-kpi"><div class="bench-kpi-label">Fase</div><div class="bench-kpi-value kpi-value-sm">${dom.esc(phaseLabel(node.phase))}</div><div class="bench-kpi-foot">Nodo ${dom.esc(dom.shortId(String(node.node_id || '').split(':').pop(), 14))}</div></div>
        <div class="bench-kpi-card overview-kpi"><div class="bench-kpi-label">Durata nodo</div><div class="bench-kpi-value">${durationS != null ? dom.fmtNum(durationS, 2) + ' s' : '—'}</div><div class="bench-kpi-foot">${node.started_at ? dom.esc(dom.fmtDate(node.started_at)) : 'Timestamp non disponibile'}</div></div>
        <div class="bench-kpi-card overview-kpi"><div class="bench-kpi-label">Artefatti output</div><div class="bench-kpi-value">${(node.output_artifact_ids || []).length}</div><div class="bench-kpi-foot">${(node.input_artifact_ids || []).length} artefatti input collegati</div></div>
        <div class="bench-kpi-card overview-kpi"><div class="bench-kpi-label">Eventi registrati</div><div class="bench-kpi-value">${events.length}</div><div class="bench-kpi-foot">${failedNodes.length} nodi in errore nell’esperimento</div></div>
      </div>

      <div class="bench-progress-bottom">
        <section class="bench-panel log-panel">
          <div class="panel-head">
            <div>
              <h3>Log · ${dom.esc(dom.compactConfig(node.configuration_id || ''))}</h3>
              <p class="panel-sub">Ultimi eventi prima dell’interruzione</p>
            </div>
          </div>
          ${logEntries.length ? `<div class="log-console">
            ${logEntries.slice(0, 10).map((entry) => `<div class="log-line">
              <span class="log-time">${dom.esc(entry.time || dom.fmtTime(entry.timestamp))}</span>
              <span class="log-level log-level-${dom.esc(String(entry.level || 'info').toLowerCase())}">${dom.esc(entry.level || 'INFO')}</span>
              <span class="log-message">${dom.esc(entry.message || '')}</span>
            </div>`).join('')}
          </div>` : `<div class="chart-empty">Nessun evento registrato per questo nodo.</div>`}
        </section>
        <section class="bench-panel resources-panel">
          <h3>Risorse e output del nodo</h3>
          <p class="panel-sub">Dati persistiti nel lineage dell’esperimento</p>
          <div class="resource-grid">
            <div class="resource-box"><span>Configurazione</span><strong>${dom.esc(dom.compactConfig(node.configuration_id || ''))}</strong></div>
            <div class="resource-box"><span>Metriche</span><strong>${node.metrics_artifact_id ? dom.shortId(node.metrics_artifact_id, 12) : '—'}</strong></div>
          </div>
          <div class="resource-meta">${events.length ? `Ultimo evento: ${dom.esc(dom.statusLabel(events[events.length - 1].status))}` : 'Nessun evento'}</div>
          <div class="detail-actions-stack">
            <button type="button" class="btn btn-secondary btn-block" id="runs-detail-explorer">Apri nel Pipeline Explorer ${dom.icon('arrowRight', 'btn-arrow')}</button>
            <button type="button" class="btn btn-secondary btn-block" id="runs-detail-artifacts">Apri artefatti salvati ${dom.icon('arrowRight', 'btn-arrow')}</button>
          </div>
        </section>
      </div>`;

    root.querySelector('#runs-detail-back').addEventListener('click', () => dom.navigate('runs'));
    root.querySelector('#runs-detail-clear').addEventListener('click', () => dom.navigate('runs'));
    root.querySelector('#runs-detail-explorer').addEventListener('click', () =>
      dom.navigate('explorer', { node_id: node.node_id })
    );
    root.querySelector('#runs-detail-artifacts').addEventListener('click', () => dom.navigate('artifacts'));
  }

  RB.pages.runs = async function renderRuns(root, ctx) {
    stopPolling();
    if (ctx.sub === 'detail') {
      const [lineage, runs] = await Promise.all([
        RB.api.getLineage(ctx.experiment),
        RB.api.getRuns(ctx.experiment),
      ]);
      detailMarkup(root, ctx, lineage, runs);
      return;
    }
    const data = await RB.api.getRuns(ctx.experiment);
    renderList(root, ctx, data);
    const hasRunning = Boolean(data.active)
      || (data.progress_rows || []).some((r) => r.status === 'running')
      || (data.question_progress || []).some((r) => r.status === 'running');
    if (hasRunning && dom.parseHash().path === 'runs') {
      view.pollTimer = setTimeout(async () => {
        if (dom.parseHash().path !== 'runs') return;
        const fresh = await RB.api.getRuns(ctx.experiment);
        if (dom.parseHash().path === 'runs') {
          renderList(root, ctx, fresh);
          if (
            fresh.active
            || (fresh.progress_rows || []).some((r) => r.status === 'running')
            || (fresh.question_progress || []).some((r) => r.status === 'running')
          ) {
            RB.pages.runs(root, ctx);
          }
        }
      }, 2000);
    }
  };
})();
