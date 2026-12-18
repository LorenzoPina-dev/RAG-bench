/* Pipeline Explorer · 05 / Diagnostica per query */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  const view = {
    taskIndex: 0,
  };

  let activeRoot = null;
  let activeCtx = null;
  let activeData = null;

  function splitLabelFor(ctx, experimentId) {
    const experiment = (ctx.context.experiments || []).find((item) => item.experiment_id === experimentId);
    if (!experiment) return 'Validation';
    return { exploration: 'Train', comparison: 'Validation', confirmation: 'Test' }[experiment.split_role] || experiment.split_role || 'Validation';
  }

  function taskLabel(task, index) {
    const record = task.record || {};
    const id = record.example_id || task.task_id || `task-${index + 1}`;
    return `Task ${dom.shortId(id, 10)}`;
  }

  function flattenMetrics(metrics, max = 18) {
    const out = [];
    const seen = new Set();
    function visit(value, prefix, depth) {
      if (out.length >= max || value == null) return;
      if (typeof value !== 'object') {
        const key = prefix || 'value';
        if (!seen.has(key)) {
          seen.add(key);
          out.push([key, value]);
        }
        return;
      }
      if (Array.isArray(value)) {
        if (value.length && value.every((item) => typeof item !== 'object')) {
          const key = prefix || 'values';
          if (!seen.has(key)) {
            seen.add(key);
            out.push([key, value.slice(0, 6).join(', ') + (value.length > 6 ? '…' : '')]);
          }
        } else if (depth < 2) {
          value.slice(0, 2).forEach((item, i) => visit(item, `${prefix}[${i}]`, depth + 1));
        }
        return;
      }
      const entries = Object.entries(value);
      const primitiveEntries = entries.filter(([, v]) => v == null || typeof v !== 'object');
      const nestedEntries = entries.filter(([, v]) => v != null && typeof v === 'object');
      primitiveEntries.forEach(([key, v]) => visit(v, prefix ? `${prefix}.${key}` : key, depth));
      if (depth < 2) {
        nestedEntries.forEach(([key, v]) => visit(v, prefix ? `${prefix}.${key}` : key, depth + 1));
      }
    }
    visit(metrics || {}, '', 0);
    return out;
  }

  function prettyJson(value) {
    try {
      const text = JSON.stringify(value, null, 2);
      return text.length > 5000 ? text.slice(0, 5000) + '\n…' : text;
    } catch (_error) {
      return String(value);
    }
  }

  function nodeListHtml(nodes, selectedId) {
    return nodes.map((node) => {
      const cls = dom.statusClass(node.status);
      return `<button type="button" class="explorer-node-row${node.node_id === selectedId ? ' is-active' : ''}" data-node-id="${dom.attr(node.node_id)}">
        <span class="status-dot status-dot-${cls}"></span>
        <span class="explorer-node-copy">
          <strong>${dom.esc(node.phase_label || node.phase)}</strong>
          <small>${dom.esc(dom.compactConfig(node.configuration_id || ''))}</small>
        </span>
        <span class="explorer-node-status text-${cls}">${dom.esc(dom.statusLabel(node.status))}</span>
      </button>`;
    }).join('');
  }

  function taskListHtml(tasks, selectedIndex) {
    if (!tasks.length) {
      return `<div class="left-empty">Nessun task persistito per questo nodo.</div>`;
    }
    return tasks.slice(0, 30).map((task, index) => {
      const record = task.record || {};
      const id = record.example_id || task.task_id || `Task ${index + 1}`;
      const status = dom.statusClass(task.status);
      return `<button type="button" class="query-item${index === selectedIndex ? ' is-active' : ''}" data-task-index="${index}">
        <span class="query-item-head"><span class="status-dot status-dot-${status}"></span><strong>${dom.esc(taskLabel(task, index))}</strong></span>
        <span class="query-item-id">${dom.esc(dom.shortId(id, 18))}</span>
        <span class="query-item-meta">${task.execution_time_s != null ? dom.esc(dom.fmtMs(task.execution_time_s)) : '-'} · ${dom.esc(dom.statusLabel(task.status))}</span>
      </button>`;
    }).join('');
  }

  function nodeTraceHtml(detail, tasks, selectedTask) {
    const configEntries = Object.entries(detail.configuration || {});
    const nodeStatus = dom.statusClass(detail.status);
    const events = Array.isArray(detail.events) ? detail.events : [];
    return `<div class="explorer-detail">
      <section class="bench-panel trace-head-panel">
        <div class="trace-head-row">
          <div>
            <h3>${dom.esc(detail.phase_label || detail.phase)} · ${dom.esc(dom.compactConfig(detail.configuration_id || ''))}</h3>
            <p class="panel-sub">Nodo ${dom.esc(detail.node_id || '')}</p>
          </div>
          <div class="trace-chips">
            ${dom.statusBadge(nodeStatus, dom.statusLabel(detail.status))}
            <span class="info-chip">${dom.esc(detail.phase_label || detail.phase)}</span>
            <span class="info-chip">${tasks.length} task persistiti</span>
          </div>
        </div>
        <div class="trace-grid-two">
          <div class="soft-card">
            <div class="soft-card-kicker">CONFIGURAZIONE</div>
            <div class="mini-kv-list">
              ${configEntries.length
                ? configEntries.map(([key, value]) => `<div><span>${dom.esc(key)}</span><strong>${dom.esc(dom.formatAny(value))}</strong></div>`).join('')
                : '<div><span>Configurazione</span><strong>—</strong></div>'}
            </div>
          </div>
          <div class="soft-card">
            <div class="soft-card-kicker">STATO E ARTEFATTI DEL NODO</div>
            <div class="mini-kv-list">
              <div><span>Stato</span><strong>${dom.esc(dom.statusLabel(detail.status))}</strong></div>
              <div><span>Artefatti input</span><strong>${(detail.input_artifact_ids || []).length}</strong></div>
              <div><span>Artefatti output</span><strong>${(detail.output_artifact_ids || []).length}</strong></div>
              <div><span>Metriche</span><strong>${detail.metrics_artifact_id ? dom.shortId(detail.metrics_artifact_id, 14) : 'non persistite'}</strong></div>
              ${detail.failure_reason ? `<div><span>Errore</span><strong class="text-danger">${dom.esc(detail.failure_reason)}</strong></div>` : ''}
            </div>
          </div>
        </div>
        ${events.length ? `<div class="event-timeline">
          ${events.slice(-6).map((event) => `<div class="event-line"><span class="event-dot status-dot-${dom.statusClass(event.status)}"></span><strong>${dom.esc(event.status || 'evento')}</strong><span>${dom.esc(dom.fmtDate(event.timestamp || '', true))}</span></div>`).join('')}
        </div>` : ''}
      </section>

      ${selectedTask ? `
        <div class="trace-grid-two">
          <section class="bench-panel">
            <div class="panel-head">
              <div>
                <h3>Task · ${dom.esc(taskLabel(selectedTask, view.taskIndex))}</h3>
                <p class="panel-sub">Record persistito nel nodo selezionato</p>
              </div>
              <span class="mini-tag">${dom.esc(dom.statusLabel(selectedTask.status))}</span>
            </div>
            <div class="soft-card">
              <div class="soft-card-kicker">RECORD DEL TASK</div>
              <div class="mini-kv-list">
                <div><span>Task ID</span><strong title="${dom.attr(selectedTask.task_id || '')}">${dom.esc(dom.shortId(selectedTask.task_id, 18))}</strong></div>
                <div><span>Example ID</span><strong title="${dom.attr((selectedTask.record || {}).example_id || '')}">${dom.esc(dom.shortId((selectedTask.record || {}).example_id || '', 18))}</strong></div>
                <div><span>Esecuzione</span><strong>${selectedTask.execution_time_s != null ? dom.esc(dom.fmtMs(selectedTask.execution_time_s)) : '—'}</strong></div>
                <div><span>Model</span><strong>${dom.esc((selectedTask.record || {}).model_name || '—')}</strong></div>
                <div><span>Input artifact</span><strong title="${dom.attr((selectedTask.record || {}).input_artifact_id || '')}">${dom.esc(dom.shortId((selectedTask.record || {}).input_artifact_id || '', 14))}</strong></div>
                <div><span>Output artifact</span><strong title="${dom.attr((selectedTask.record || {}).output_artifact_id || '')}">${dom.esc(dom.shortId((selectedTask.record || {}).output_artifact_id || '', 14))}</strong></div>
              </div>
            </div>
          </section>
          <section class="bench-panel">
            <div class="panel-head">
              <div>
                <h3>Metriche del task</h3>
                <p class="panel-sub">Valori reali estratti dal record Parquet</p>
              </div>
            </div>
            ${(() => {
              const entries = flattenMetrics(selectedTask.metrics, 16);
              if (!entries.length) return dom.emptyState('Nessuna metrica', 'Il task non contiene metriche persistite.');
              return `<div class="task-metric-list">
                ${entries.map(([key, value]) => `<div class="task-metric-row"><span title="${dom.attr(key)}">${dom.esc(key)}</span><strong title="${dom.attr(dom.formatAny(value))}">${dom.esc(dom.formatAny(value))}</strong></div>`).join('')}
              </div>`;
            })()}
          </section>
        </div>

        <section class="bench-panel">
          <div class="panel-head">
            <div>
              <h3>Trace payload del task</h3>
              <p class="panel-sub">Record e metriche salvati nel Parquet del nodo</p>
            </div>
            <span class="mini-tag">${tasks.length} TASK</span>
          </div>
          <div class="payload-grid">
            <div class="code-card">
              <div class="code-card-head">RECORD</div>
              <pre>${dom.esc(prettyJson(selectedTask.record || {}))}</pre>
            </div>
            <div class="code-card">
              <div class="code-card-head">METRICHE</div>
              <pre>${dom.esc(prettyJson(selectedTask.metrics || {}))}</pre>
            </div>
          </div>
        </section>

        <div class="trace-metrics-strip">
          <div><span>Task</span><strong>${dom.esc(taskLabel(selectedTask, view.taskIndex))}</strong></div>
          <div><span>Stato</span><strong>${dom.esc(dom.statusLabel(selectedTask.status))}</strong></div>
          <div><span>Latenza task</span><strong>${selectedTask.execution_time_s != null ? dom.esc(dom.fmtMs(selectedTask.execution_time_s)) : '—'}</strong></div>
          <div><span>Metriche esposte</span><strong>${flattenMetrics(selectedTask.metrics, 99).length}</strong></div>
        </div>
      ` : `
        <section class="bench-panel">
          ${dom.emptyState('Nessun task per questo nodo', detail.failure_reason || 'Il nodo selezionato non contiene record di task persistiti. Seleziona un altro nodo nella barra laterale.', `<button type="button" class="btn btn-secondary" id="explorer-open-lineage-empty">Apri lineage ${dom.icon('arrowRight', 'btn-arrow')}</button>`)}
        </section>
      `}
    </div>`;
  }

  function renderExplorer(root, ctx, data) {
    activeData = data;
    const nodes = data.nodes || [];
    const details = data.node_detail;
    const tasks = data.tasks || [];
    const selectedNodeId = data.selected_node_id || (nodes[0] && nodes[0].node_id);
    if (view.taskIndex >= tasks.length) view.taskIndex = 0;
    const selectedTask = tasks[view.taskIndex] || null;
    const phaseLabel = details ? details.phase_label || details.phase : 'Nodo';
    const configLabel = details ? dom.compactConfig(details.configuration_id || '') : '';
    const splitLabel = splitLabelFor(ctx, data.experiment_id || ctx.experiment);
    const nodeStatus = details ? dom.statusClass(details.status) : 'pending';

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '05 / DIAGNOSTICA PER QUERY',
        title: 'Pipeline Explorer',
        description: 'Traccia una query dal documento sorgente alla risposta con citazioni.',
        actions: `${dom.arrowButton('Vedi lineage', 'type="button" id="explorer-open-lineage"', 'btn btn-secondary')}`,
      })}

      <div class="toolbar-chips">
        ${details ? `<span class="info-chip is-strong">${dom.esc(phaseLabel)} · ${dom.esc(configLabel)}</span>` : ''}
        <span class="info-chip">${dom.esc(splitLabel)}</span>
        ${details ? dom.statusBadge(nodeStatus, dom.statusLabel(details.status)) : ''}
        <span class="info-chip is-success">Traccia salvata</span>
        <span class="toolbar-meta">${tasks.length} task persistiti nel nodo</span>
      </div>

      <div class="explorer-layout">
        <aside class="bench-panel explorer-left">
          <h3>Query disponibili</h3>
          <p class="panel-sub">${dom.esc(phaseLabel)}${details ? ` · ${dom.esc(dom.compactConfig(details.configuration_id || ''))}` : ''}</p>
          <div class="query-list">
            ${taskListHtml(tasks, view.taskIndex)}
          </div>
          <div class="left-section-label">NODI DELLA PIPELINE</div>
          <div class="node-list">
            ${nodes.length ? nodeListHtml(nodes, selectedNodeId) : '<div class="left-empty">Nessun nodo DAG persistito.</div>'}
          </div>
        </aside>
        <div class="explorer-right">
          ${details
            ? nodeTraceHtml(details, tasks, selectedTask)
            : `<section class="bench-panel">${dom.emptyState('Nessun nodo selezionato', 'Lo snapshot non contiene nodi DAG per questo esperimento.')}</section>`}
        </div>
      </div>`;

    root.querySelector('#explorer-open-lineage').addEventListener('click', () =>
      dom.navigate('lineage', selectedNodeId ? { node_id: selectedNodeId } : {})
    );
    const emptyLineage = root.querySelector('#explorer-open-lineage-empty');
    if (emptyLineage) emptyLineage.addEventListener('click', () => dom.navigate('lineage', selectedNodeId ? { node_id: selectedNodeId } : {}));

    root.querySelectorAll('[data-task-index]').forEach((button) => {
      button.addEventListener('click', () => {
        view.taskIndex = Number(button.dataset.taskIndex || 0);
        renderExplorer(root, ctx, activeData);
      });
    });
    root.querySelectorAll('[data-node-id]').forEach((button) => {
      button.addEventListener('click', async () => {
        const nodeId = button.dataset.nodeId;
        view.taskIndex = 0;
        try {
          const next = await RB.api.getExplorer(ctx.experiment, nodeId);
          renderExplorer(root, ctx, next);
        } catch (error) {
          dom.toast(error.message || String(error), 'danger');
        }
      });
    });
  }

  RB.pages.explorer = async function renderExplorerPage(root, ctx) {
    activeRoot = root;
    activeCtx = ctx;
    view.taskIndex = 0;
    const nodeId = ctx.params.node_id || null;
    const data = await RB.api.getExplorer(ctx.experiment, nodeId);
    renderExplorer(root, ctx, data);
  };
})();
