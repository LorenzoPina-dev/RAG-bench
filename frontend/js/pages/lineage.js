/* DAG / Lineage · 06 / Provenienza */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  const PHASE_ORDER = ['chunking', 'embedding', 'query_processing', 'retrieval', 'reranking', 'prompting', 'context', 'evaluation'];
  const PHASE_INDEX = { chunking: '02', embedding: '03', query_processing: '04', retrieval: '05', reranking: '06', prompting: '08', context: '07', evaluation: '09' };

  const view = {
    selectedNodeId: null,
  };

  function configSummary(configuration) {
    const entries = Object.entries(configuration || {});
    if (!entries.length) return 'Configurazione non specificata';
    return entries
      .slice(0, 3)
      .map(([key, value]) => `${key}=${typeof value === 'object' ? JSON.stringify(value) : value}`)
      .join(' · ');
  }

  function nodeCard(node) {
    const cls = dom.statusClass(node.status);
    const selected = node.node_id === view.selectedNodeId;
    return `<button type="button" class="dag-node dag-node-${cls}${selected ? ' is-selected' : ''}" data-dag-node="${dom.attr(node.node_id)}" title="${dom.attr((node.label || node.node_id) + (node.skip_reason ? ' · ' + node.skip_reason : ''))}">
      <span class="dag-node-kicker">${dom.esc(PHASE_INDEX[node.phase] || '--')} ${dom.esc((node.phase_label || node.phase || '').toUpperCase())}</span>
      <span class="dag-node-id">${dom.esc(dom.compactConfig(node.configuration_id || dom.shortId(node.node_id, 14)))}</span>
      <span class="dag-node-detail">${dom.esc(configSummary(node.configuration))}</span>
      <span class="dag-node-status dag-status-${cls}">${dom.statusIcon(cls)} ${dom.esc(dom.statusLabel(node.status))}</span>
    </button>`;
  }

  function drawEdges(root) {
    const stage = root.querySelector('#dag-stage');
    const svg = root.querySelector('#dag-edges');
    if (!stage || !svg || !activeNodes.length) return;
    const stageRect = stage.getBoundingClientRect();
    const nodeEls = Array.from(stage.querySelectorAll('[data-dag-node]'));
    const rectFor = (id) => {
      const el = nodeEls.find((item) => item.dataset.dagNode === id);
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      return {
        left: rect.left - stageRect.left,
        right: rect.right - stageRect.left,
        top: rect.top - stageRect.top,
        bottom: rect.bottom - stageRect.top,
        midY: rect.top - stageRect.top + rect.height / 2,
      };
    };
    svg.setAttribute('width', String(stage.scrollWidth));
    svg.setAttribute('height', String(stage.scrollHeight));
    svg.setAttribute('viewBox', `0 0 ${stage.scrollWidth} ${stage.scrollHeight}`);
    svg.innerHTML = '';
    const ns = 'http://www.w3.org/2000/svg';
    activeNodes.forEach((node) => {
      const child = rectFor(node.node_id);
      if (!child) return;
      (node.parent_node_ids || []).forEach((parentId) => {
        const parent = rectFor(parentId);
        if (!parent) return;
        const x1 = parent.right;
        const y1 = parent.midY;
        const x2 = child.left;
        const y2 = child.midY;
        const sameColumn = Math.abs(x2 - x1) < 4;
        const path = document.createElementNS(ns, 'path');
        let d;
        if (sameColumn) {
          d = `M ${x1} ${y1} C ${x1 + 34} ${y1}, ${x2 - 34} ${y2}, ${x2} ${y2}`;
        } else {
          const mid = x1 + (x2 - x1) / 2;
          d = `M ${x1} ${y1} C ${mid} ${y1}, ${mid} ${y2}, ${x2} ${y2}`;
        }
        path.setAttribute('d', d);
        path.setAttribute('fill', 'none');
        const failed = node.status === 'failed';
        path.setAttribute('stroke', failed ? '#cf4558' : '#8fa5c4');
        path.setAttribute('stroke-width', failed ? '1.5' : '1.35');
        if (failed) path.setAttribute('stroke-dasharray', '5 4');
        svg.appendChild(path);
      });
    });
  }

  let activeNodes = [];

  function detailCards(nodes, selected, experimentId) {
    if (!selected) return '';
    const others = nodes.filter((node) => node.node_id !== selected.node_id);
    const failure = nodes.find((node) => node.status === 'failed') || others[0] || selected;
    const selectedStatus = dom.statusClass(selected.status);
    const failureStatus = dom.statusClass(failure.status);
    const selectedConfig = Object.entries(selected.configuration || {});
    return `<div class="lineage-bottom-grid">
      <section class="bench-panel lineage-detail-card">
        <h3>${dom.esc(selected.phase_label || selected.phase)} · ${dom.esc(dom.compactConfig(selected.configuration_id || ''))}</h3>
        <p class="panel-sub">${dom.esc(configSummary(selected.configuration))}${selected.branch ? ` · branch ${dom.esc(selected.branch)}` : ''}</p>
        <div class="lineage-detail-tags">
          ${dom.statusBadge(selectedStatus, dom.statusLabel(selected.status))}
          <span class="soft-tag">${(selected.output_artifact_ids || []).length} artefatti output</span>
          ${selected.parent_node_ids && selected.parent_node_ids.length ? `<span class="soft-tag">${selected.parent_node_ids.length} dipendenze</span>` : '<span class="soft-tag">radice</span>'}
        </div>
        ${selectedConfig.length ? `<div class="lineage-config-grid">${selectedConfig.map(([key, value]) => `<div><span>${dom.esc(key)}</span><strong>${dom.esc(dom.formatAny(value))}</strong></div>`).join('')}</div>` : ''}
        <div class="lineage-detail-actions">
          <button type="button" class="btn btn-secondary" id="lineage-open-explorer">Apri nel Pipeline Explorer ${dom.icon('arrowRight', 'btn-arrow')}</button>
          <button type="button" class="btn btn-ghost" id="lineage-open-artifacts">Vedi artefatti</button>
        </div>
      </section>
      <section class="bench-panel lineage-detail-card${failure.status === 'failed' ? ' is-failure' : ''}">
        <h3>${dom.esc(failure.phase_label || failure.phase)} · ${dom.esc(dom.compactConfig(failure.configuration_id || ''))}</h3>
        <p class="panel-sub">${dom.esc(configSummary(failure.configuration))}${failure.branch ? ` · branch ${dom.esc(failure.branch)}` : ''}</p>
        <div class="lineage-detail-tags">
          ${dom.statusBadge(failureStatus, dom.statusLabel(failure.status))}
          ${failure.skip_reason ? `<span class="status-pill status-failed">! Errore registrato</span>` : ''}
        </div>
        ${failure.skip_reason
          ? `<p class="lineage-error-copy">${dom.esc(failure.skip_reason)}</p>`
          : `<p class="lineage-error-copy">Nessun errore registrato su questo nodo. Seleziona un nodo con stato failed per ispezionare la causa.</p>`}
        <div class="lineage-detail-actions">
          <button type="button" class="btn btn-secondary" id="lineage-open-failure">${failure.status === 'failed' ? 'Apri diagnostica' : 'Apri nodo nel Explorer'} ${dom.icon('arrowRight', 'btn-arrow')}</button>
          <button type="button" class="btn btn-ghost" id="lineage-open-runs">Torna ai run</button>
        </div>
      </section>
    </div>`;
  }

  function renderLineage(root, ctx, data) {
    const nodes = data.nodes || [];
    activeNodes = nodes;
    if (!view.selectedNodeId || !nodes.some((node) => node.node_id === view.selectedNodeId)) {
      const preferred = ctx.params.node_id && nodes.find((node) => node.node_id === ctx.params.node_id);
      view.selectedNodeId = preferred
        ? preferred.node_id
        : (nodes.find((node) => node.status === 'completed' && node.parent_node_ids && node.parent_node_ids.length) || nodes[0] || {}).node_id || null;
    }
    const selected = nodes.find((node) => node.node_id === view.selectedNodeId) || null;
    const experimentId = data.experiment_id || ctx.experiment || '';
    const experiment = (ctx.context.experiments || []).find((item) => item.experiment_id === experimentId) || {};
    const splitLabel = { exploration: 'Train', comparison: 'Validation', confirmation: 'Test' }[experiment.split_role] || experiment.split_role || 'Validation';
    const phasesPresent = PHASE_ORDER.filter((phase) => nodes.some((node) => node.phase === phase));
    nodes.forEach((node) => {
      if (!phasesPresent.includes(node.phase)) phasesPresent.push(node.phase);
    });

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '06 / PROVENIENZA',
        title: 'DAG / Lineage',
        description: 'Segui le dipendenze tra dataset, configurazioni, run e artefatti.',
        actions: `${dom.arrowButton('Torna ai run', 'type="button" id="lineage-top-runs"', 'btn btn-secondary')}`,
      })}

      <div class="toolbar-chips">
        <span class="info-chip is-strong">${dom.esc(experimentId ? 'EXP-' + dom.shortId(experimentId.split('_').pop(), 8) : '—')}</span>
        <span class="info-chip">${dom.esc(splitLabel)}</span>
        <span class="info-chip">Vista: fasi + artefatti</span>
        <span class="toolbar-meta">${nodes.length} nodi DAG · ${nodes.reduce((acc, node) => acc + ((node.parent_node_ids || []).length), 0)} dipendenze</span>
      </div>

      <section class="bench-panel dag-panel">
        <div class="panel-head">
          <div>
            <h3>Dipendenze dell’esperimento</h3>
            <p class="panel-sub">${nodes.length ? `Percorso con ${nodes.filter((node) => node.status === 'completed').length} nodi completati · ${nodes.filter((node) => node.status === 'failed').length} in errore` : 'Nessun nodo persistito nello snapshot'}</p>
          </div>
          <div class="dag-legend">
            <span class="legend-chip">◆ Artefatto</span>
            <span class="legend-chip">▢ Configurazione</span>
          </div>
        </div>
        ${nodes.length ? `
          <div class="dag-scroll">
            <div class="dag-stage" id="dag-stage">
              <svg class="dag-edges" id="dag-edges" aria-hidden="true"></svg>
              <div class="dag-grid" style="grid-template-columns: repeat(${Math.max(1, phasesPresent.length)}, minmax(150px, 1fr));">
                ${phasesPresent.map((phase) => {
                  const phaseNodes = nodes.filter((node) => node.phase === phase);
                  const label = phaseNodes[0] ? phaseNodes[0].phase_label || phaseNodes[0].phase : phase;
                  return `<div class="dag-column">
                    <div class="dag-col-title">${dom.esc(PHASE_INDEX[phase] || '--')} ${dom.esc(String(label).toUpperCase())}</div>
                    <div class="dag-col-nodes">${phaseNodes.map(nodeCard).join('')}</div>
                  </div>`;
                }).join('')}
              </div>
            </div>
          </div>` : `<div class="chart-empty">Nessun nodo disponibile per costruire il grafo.</div>`}
      </section>

      ${detailCards(nodes, selected, experimentId)}`;

    root.querySelector('#lineage-top-runs').addEventListener('click', () => dom.navigate('runs'));
    root.querySelectorAll('[data-dag-node]').forEach((nodeEl) => {
      nodeEl.addEventListener('click', () => {
        view.selectedNodeId = nodeEl.dataset.dagNode;
        renderLineage(root, ctx, data);
      });
    });
    const openExplorer = root.querySelector('#lineage-open-explorer');
    if (openExplorer) openExplorer.addEventListener('click', () =>
      dom.navigate('explorer', { node_id: view.selectedNodeId || '' })
    );
    const openArtifacts = root.querySelector('#lineage-open-artifacts');
    if (openArtifacts) openArtifacts.addEventListener('click', () => dom.navigate('artifacts'));
    const openFailure = root.querySelector('#lineage-open-failure');
    if (openFailure) openFailure.addEventListener('click', () => {
      const failure = nodes.find((node) => node.status === 'failed') || selected;
      dom.navigate('explorer', { node_id: failure ? failure.node_id : '' });
    });
    const openRuns = root.querySelector('#lineage-open-runs');
    if (openRuns) openRuns.addEventListener('click', () => dom.navigate('runs'));

    window.requestAnimationFrame(() => drawEdges(root));
    window.setTimeout(() => drawEdges(root), 90);
  }

  RB.pages.lineage = async function renderLineagePage(root, ctx) {
    const data = await RB.api.getLineage(ctx.experiment);
    renderLineage(root, ctx, data);
  };
})();
