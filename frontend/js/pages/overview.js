/* Overview · 01 / Monitoraggio */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  function phaseCard(card) {
    const cls = dom.statusClass(card.status);
    return `<div class="bench-phase-card phase-${cls}">
      <div class="bench-phase-index">${dom.esc(card.index)}</div>
      <div class="bench-phase-name">${dom.esc(card.label)}</div>
      <div class="bench-phase-status phase-status-${cls}">${dom.statusIcon(cls)} ${dom.esc(card.status_label || dom.statusLabel(card.status))}</div>
    </div>`;
  }

  function kpiCard(kpi) {
    const raw = kpi.value;
    const display = typeof raw === 'number'
      ? (Number.isInteger(raw) ? dom.fmtInt(raw) : dom.fmtMetric(raw))
      : String(raw == null ? '—' : raw);
    const tone = kpi.tone || 'neutral';
    return `<div class="bench-kpi-card overview-kpi">
      <div class="bench-kpi-label" title="${dom.attr(kpi.label)}">${dom.esc(kpi.label)}</div>
      <div class="bench-kpi-value">${dom.esc(display)}</div>
      <div class="bench-kpi-foot kpi-foot-${tone}">${dom.esc(kpi.foot || '')}</div>
    </div>`;
  }

  function activityRow(item) {
    const cls = dom.statusClass(item.status);
    const rawLabel = item.label && item.label !== '—'
      ? String(item.label).replace(/^[\s·]+/, '')
      : '';
    const label = rawLabel ? ` · ${dom.compactConfig(rawLabel)}` : '';
    return `<button type="button" class="activity-row" data-node="${dom.attr(item.node_id || '')}" title="Apri nel lineage">
      <span class="activity-copy">
        <span class="activity-main"><b>${dom.esc(item.time || '—')}</b> ${dom.esc(item.phase_label || item.phase)} · ${dom.esc(dom.compactConfig(item.configuration_id || ''))}${dom.esc(label)}</span>
      </span>
      ${dom.statusBadge(cls, item.status_label || dom.statusLabel(cls))}
    </button>`;
  }

  RB.pages.overview = async function renderOverview(root, ctx) {
    const data = await RB.api.getOverview(ctx.experiment);
    const metadata = data.metadata || {};
    const banner = data.banner || {};
    const kpis = data.kpis || [];
    const cards = data.pipeline_cards || [];
    const activity = (data.recent_activity || []).slice(0, 5);
    const diagnostics = data.diagnostics || [];
    const failedDiagnostic = diagnostics[0] || null;
    const splitLabel = metadata.split_label || 'Validation';
    const status = banner.status || metadata.status || 'unknown';
    const statusText = status === 'completed'
      ? `${splitLabel.toUpperCase()} COMPLETATA`
      : status === 'running' || status === 'created'
        ? `${splitLabel.toUpperCase()} IN CORSO`
        : status === 'failed'
          ? `${splitLabel.toUpperCase()} · ERRORE`
          : `${splitLabel.toUpperCase()} IN ATTESA`;
    const experimentId = data.experiment_id || ctx.experiment || '';
    const shortExp = banner.experiment_short ? `EXP-${banner.experiment_short}` : '';

    root.innerHTML = `
      ${dom.pageHeading({
        eyebrow: '01 / MONITORAGGIO',
        title: 'Overview',
        description: 'Monitora qualità, costi e avanzamento della pipeline RAG.',
        actions: `<button type="button" class="btn btn-primary" id="overview-new-experiment">${dom.icon('plus', 'btn-icon')} Nuovo esperimento</button>`,
      })}

      <section class="run-banner overview-banner">
        <div class="run-banner-inner">
          <div class="banner-copy">
            <div class="banner-label${status === 'failed' ? ' is-failed' : ''}"><span class="banner-dot"></span>${dom.esc(statusText)}</div>
            <div class="banner-title">${dom.esc(banner.title || `Benchmark ${metadata.subset || ''}`)}</div>
            <div class="banner-foot">${dom.esc([shortExp, metadata.subset, metadata.seed != null ? `seed ${metadata.seed}` : ''].filter(Boolean).join(' · '))}</div>
          </div>
          <div class="banner-progress">
            <div class="banner-progress-head"><span>Configurazioni completate</span><strong>${dom.fmtPct(banner.percent, 0)}</strong></div>
            <div class="bench-progress-track"><div class="bench-progress-fill" style="width:${Math.max(0, Math.min(100, Number(banner.percent || 0)))}%"></div></div>
            <div class="banner-progress-detail">${dom.esc(banner.detail || '')}</div>
          </div>
        </div>
      </section>

      <div class="bench-kpi-grid overview-kpis">
        ${kpis.map(kpiCard).join('')}
      </div>

      <section class="bench-panel overview-pipeline">
        <div class="panel-head">
          <div>
            <h3>Pipeline end-to-end</h3>
            <p class="panel-sub">Stato per fase · ${dom.esc(shortExp || experimentId)}${metadata.seed != null ? ` · seed ${dom.esc(metadata.seed)}` : ''}${data.banner ? ` · ${dom.esc(data.banner.detail || '')}` : ''}</p>
          </div>
          ${dom.arrowButton('Apri lineage', `type="button" id="overview-open-lineage"`, 'btn btn-secondary')}
        </div>
        <div class="pipeline-scroll">
          <div class="bench-pipeline-strip">${cards.map(phaseCard).join('')}</div>
        </div>
      </section>

      <div class="overview-bottom">
        <section class="bench-panel recent-panel">
          <div class="panel-head">
            <div>
              <h3>Attività recente</h3>
              <p class="panel-sub">Ultimi nodi eseguiti nello snapshot persistito</p>
            </div>
            ${dom.arrowButton('Tutti i run', 'type="button" id="overview-all-runs"', 'btn btn-secondary')}
          </div>
          <div class="activity-list">
            ${activity.length
              ? activity.map(activityRow).join('')
              : dom.emptyState('Nessuna attività', 'Lo snapshot non contiene ancora nodi DAG registrati.')}
          </div>
        </section>

        <section class="bench-panel diagnostic-panel">
          ${failedDiagnostic
            ? `<div class="diagnostic-kicker">${dom.icon('warning', 'inline-icon')} ERRORE DA VERIFICARE</div>
               <h3 class="diagnostic-title">${dom.esc(cleanReason(failedDiagnostic.reason))}</h3>
               <div class="diagnostic-meta">${dom.esc((failedDiagnostic.phase_label || failedDiagnostic.phase || 'Fase') + ' · ' + (failedDiagnostic.configuration_id || ''))}${failedDiagnostic.time ? ' · ' + dom.esc(failedDiagnostic.time) : ''}</div>
               <p class="diagnostic-body">${dom.esc(failedDiagnostic.reason || 'Il nodo ha registrato un errore durante l’esecuzione.')}</p>
               <div class="diagnostic-actions">
                 <button type="button" class="btn btn-secondary" id="overview-open-detail">Apri dettaglio ${dom.icon('arrowRight', 'btn-arrow')}</button>
                 <button type="button" class="btn btn-ghost" id="overview-open-explorer">Pipeline Explorer</button>
               </div>`
            : `<div class="diagnostic-kicker diagnostic-kicker-ok">${dom.icon('check', 'inline-icon')} NESSUN ERRORE REGISTRATO</div>
               <h3 class="diagnostic-title">Tutti i nodi sono in regola</h3>
               <p class="diagnostic-body">Lo snapshot persistito non contiene nodi in errore o saltati.</p>
               <div class="diagnostic-actions"><button type="button" class="btn btn-secondary" id="overview-open-lineage-2">Apri lineage ${dom.icon('arrowRight', 'btn-arrow')}</button></div>`}
        </section>
      </div>`;

    root.querySelector('#overview-new-experiment').addEventListener('click', () => dom.navigate('studio'));
    root.querySelector('#overview-open-lineage').addEventListener('click', () => dom.navigate('lineage'));
    root.querySelector('#overview-all-runs').addEventListener('click', () => dom.navigate('runs'));
    const lineage2 = root.querySelector('#overview-open-lineage-2');
    if (lineage2) lineage2.addEventListener('click', () => dom.navigate('lineage'));
    root.querySelectorAll('.activity-row').forEach((row) => {
      row.addEventListener('click', () => {
        if (row.dataset.node) dom.navigate('lineage', { node_id: row.dataset.node });
        else dom.navigate('lineage');
      });
    });
    if (failedDiagnostic) {
      root.querySelector('#overview-open-detail').addEventListener('click', () =>
        dom.navigate('runs/detail', { node_id: failedDiagnostic.node_id || '', experiment: experimentId })
      );
      root.querySelector('#overview-open-explorer').addEventListener('click', () =>
        dom.navigate('explorer', { node_id: failedDiagnostic.node_id || '' })
      );
    }
  };

  function cleanReason(reason) {
    const text = String(reason || 'Errore di esecuzione');
    const first = text.split('\n')[0];
    return first.length > 70 ? first.slice(0, 67) + '…' : first;
  }
})();
