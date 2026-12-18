/* Single-page application shell and hash router. */
(function () {
  const RB = (window.RB = window.RB || {});
  const { dom } = RB;

  const NAV_WORKSPACE = [
    ['overview', 'Overview', 'overview'],
    ['studio', 'Studio & Parametri', 'studio'],
    ['runs', 'Runs Live', 'runs'],
    ['validation', 'Confronto & Test', 'validation'],
  ];
  const NAV_OPERATIONS = [
    ['test-results', 'Test Results', 'test'],
    ['explorer', 'Pipeline Explorer', 'explorer'],
    ['artifacts', 'Artifacts', 'artifacts'],
    ['settings', 'Settings', 'settings'],
  ];
  const ROUTE_LABELS = {
    ...Object.fromEntries([...NAV_WORKSPACE, ...NAV_OPERATIONS]),
    lineage: 'DAG / Lineage',
    comparison: 'Analisi comparativa',
  };
  // Views that cannot render without a persisted experiment snapshot.
  const EXPERIMENT_ROUTES = new Set(['overview', 'validation', 'explorer', 'lineage', 'artifacts']);

  const state = {
    context: null,
    experiment: null,
    renderToken: 0,
    loading: false,
    routeKey: null,
  };

  function experimentShort(id) {
    if (!id) return '—';
    const match = String(id).match(/_([^_]+)$/);
    return match ? `EXP-${match[1]}` : id;
  }

  function experimentStatusLabel(status) {
    return {
      created: 'IN AVVIO',
      completed: 'COMPLETATO',
      running: 'IN CORSO',
      failed: 'ERRORE',
      pending: 'IN CODA',
      unknown: 'SCONOSCIUTO',
    }[status] || String(status || '').toUpperCase();
  }

  /** Readable option label: short id, date, subset and state. */
  function experimentOptionLabel(item) {
    const bits = [experimentShort(item.experiment_id)];
    if (item.created_at) bits.push(dom.fmtDate(item.created_at, false));
    if (item.subset) bits.push(item.subset);
    if (item.status) bits.push(experimentStatusLabel(item.status).toLowerCase());
    return bits.join(' · ');
  }

  function updatedLabel(context) {
    if (!context || !context.generated_at) return '';
    return `Aggiornato ${dom.fmtTime(context.generated_at)}`;
  }

  function focusPage() {
    const root = document.getElementById('page-root');
    if (root) root.focus({ preventScroll: true });
  }

  function announce(message) {
    const node = document.getElementById('route-announcer');
    if (node) node.textContent = message;
  }

  function navItem(route, label, iconName) {
    const active = RB.dom.parseHash().path === route;
    return `<a class="bench-nav-button${active ? ' is-active' : ''}" href="#/${route}" data-nav="${route}"${
      active ? ' aria-current="page"' : ''
    }>${dom.icon(iconName, 'nav-icon')}<span>${dom.esc(label)}</span></a>`;
  }

  function renderShell() {
    const context = state.context || {};
    const dataset = context.dataset || {};
    const experiments = Array.isArray(context.experiments) ? context.experiments : [];
    const selected = experiments.find((item) => item.experiment_id === state.experiment);
    const options = experiments.length
      ? experiments
          .map((item) => {
            const active = item.experiment_id === state.experiment ? ' selected' : '';
            return `<option value="${dom.attr(item.experiment_id)}"${active}>${dom.esc(experimentOptionLabel(item))}</option>`;
          })
          .join('')
      : '<option value="">Nessun esperimento</option>';

    const appVersion = context.version || '0.0.0';
    const datasetValue = dataset.id || 'dataset';
    const projectValue = context.project || 'Workspace';
    const experimentValue = selected ? experimentShort(selected.experiment_id) : 'Nessuna run';

    document.title = `RAGBench · ${ROUTE_LABELS[dom.parseHash().path] || 'Workspace'}`;

    document.getElementById('app').outerHTML = `
      <div id="app" class="bench-shell">
        <a class="skip-link" href="#page-root" data-skip-link>Vai al contenuto</a>
        <aside class="bench-sidebar">
          <div class="bench-brand">
            <div class="bench-brand-mark">${dom.icon('logo', 'brand-icon')}</div>
            <div class="bench-brand-title">RAG Bench</div>
          </div>
          <div class="bench-workspace" title="Workspace">
            <span class="bench-workspace-mark">${dom.icon('workspace', 'workspace-icon')}</span>
            <span class="bench-workspace-name">${dom.esc(projectValue)}</span>
          </div>
          <div class="bench-nav-label">WORKSPACE</div>
          <nav class="nav-stack" aria-label="Workspace">
            ${NAV_WORKSPACE.map(([route, label, iconName]) => navItem(route, label, iconName)).join('')}
          </nav>
          <div class="bench-nav-label bench-nav-label-secondary">OPERAZIONI</div>
          <nav class="nav-stack" aria-label="Operazioni">
            ${NAV_OPERATIONS.map(([route, label, iconName]) => navItem(route, label, iconName)).join('')}
          </nav>
          <div class="bench-environment">
            <div class="bench-sidebar-divider"></div>
            <div class="bench-environment-label">${dom.icon('chip', 'env-icon')} AMBIENTE LOCALE</div>
            <div class="bench-environment-detail">${dom.esc(context.app || 'RAGBench')} / v${dom.esc(appVersion)}</div>
          </div>
        </aside>
        <div class="bench-main">
          <header class="bench-topbar">
            <div class="bench-context-item is-optional"><div class="bench-context-label">Progetto</div><div class="bench-context-value">${dom.esc(projectValue)}</div></div>
            <div class="bench-context-separator is-optional">/</div>
            <div class="bench-context-item is-optional"><div class="bench-context-label">Dataset</div><div class="bench-context-value" title="${dom.attr(dataset.id || '')}">${dom.esc(datasetValue)}</div></div>
            <div class="bench-context-separator is-optional">/</div>
            <div class="bench-context-item experiment-context">
              <div class="bench-context-label">Esperimento</div>
              <div class="experiment-select-wrap">
                <select id="experiment-select" class="experiment-select" title="${dom.attr(state.experiment || '')}" ${experiments.length ? '' : 'disabled'}>${options}</select>
                <span class="select-chevron">▾</span>
              </div>
            </div>
            <div class="topbar-right">
              <span class="topbar-updated" title="Cartella letta: ${dom.attr(context.results_dir || 'results/experiments')}">${dom.esc(updatedLabel(context))}</span>
              <button type="button" class="topbar-refresh" id="refresh-context" title="Ricarica i dati dal disco" aria-label="Ricarica i dati dal disco">${dom.icon('refresh', 'refresh-icon')}</button>
              <span class="bench-context-badge topbar-badge">${dom.icon('chip', 'badge-icon')} DATI LOCALI${selected && selected.status ? ' · ' + dom.esc(experimentStatusLabel(selected.status)) : ''}</span>
            </div>
          </header>
          <main id="page-root" class="bench-content" tabindex="-1"></main>
          <div id="route-announcer" class="sr-only" role="status" aria-live="polite"></div>
        </div>
      </div>`;

    const select = document.getElementById('experiment-select');
    if (select) {
      select.addEventListener('change', () => {
        state.experiment = select.value || null;
        try {
          window.localStorage.setItem('ragbench.experiment', state.experiment || '');
        } catch (_error) {
          /* noop */
        }
        renderRoute();
      });
    }

    const skip = document.querySelector('[data-skip-link]');
    if (skip) {
      skip.addEventListener('click', (event) => {
        event.preventDefault();
        focusPage();
      });
    }

    const refresh = document.getElementById('refresh-context');
    if (refresh) {
      refresh.addEventListener('click', async () => {
        if (refresh.disabled) return;
        refresh.disabled = true;
        refresh.classList.add('is-spinning');
        try {
          await RB.app.reload();
          dom.toast('Dati ricaricati dal disco.', 'success');
        } catch (error) {
          dom.toast('Ricaricamento non riuscito: ' + (error.message || String(error)), 'danger');
        } finally {
          refresh.disabled = false;
          refresh.classList.remove('is-spinning');
        }
      });
    }
    updateActiveNav();
  }

  function updateActiveNav() {
    const { path } = dom.parseHash();
    document.querySelectorAll('[data-nav]').forEach((link) => {
      const active = link.dataset.nav === path;
      link.classList.toggle('is-active', active);
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    });
  }

  function loadingMarkup() {
    return `<div class="page-loading"><div class="skeleton-line skeleton-sm"></div><div class="skeleton-line skeleton-title"></div><div class="skeleton-line skeleton-sub"></div><div class="skeleton-panels"><div class="skeleton-panel"></div><div class="skeleton-panel"></div><div class="skeleton-panel"></div></div></div>`;
  }

  function errorMarkup(error) {
    return `${dom.pageHeading({
      eyebrow: 'RAGBENCH / ERRORE',
      title: 'Impossibile caricare la vista',
      description: 'Il backend locale non ha restituito i dati richiesti.',
    })}
      <div class="bench-panel error-panel">
        ${dom.emptyState('Errore di caricamento', error.message || String(error), '<button class="btn btn-primary" id="retry-route">Riprova</button>')}
      </div>`;
  }

  function noExperimentMarkup(routeLabel) {
    const context = state.context || {};
    const resultsDir = context.results_dir || 'results/experiments';
    return `${dom.pageHeading({
      eyebrow: 'RAGBENCH / AVVIO',
      title: routeLabel,
      description: 'Questa vista legge uno snapshot di esperimento, ma nella cartella dei risultati non ce n’è ancora nessuno.',
    })}
      <div class="bench-panel">
        ${dom.emptyState(
          'Nessun esperimento persistito',
          `Avvia un esperimento da Experiment Studio, oppure copia i risultati della pipeline nella cartella indicata qui sotto. Poi ricarica i dati.`,
          `<div class="empty-actions">
            <button type="button" class="btn btn-primary" id="no-exp-studio">Apri Experiment Studio</button>
            <button type="button" class="btn btn-secondary" id="no-exp-reload">Ricarica</button>
          </div>
          <div class="setup-command"><code>${dom.esc(resultsDir)}</code></div>`,
          'info'
        )}
      </div>`;
  }

  function bindNoExperiment(root) {
    const studio = root.querySelector('#no-exp-studio');
    if (studio) studio.addEventListener('click', () => dom.navigate('studio'));
    const reload = root.querySelector('#no-exp-reload');
    if (reload) {
      reload.addEventListener('click', async () => {
        dom.setBusy(reload, true, 'Ricarico…');
        try {
          await RB.app.reload();
        } catch (error) {
          dom.setBusy(reload, false);
          dom.toast('Ricaricamento non riuscito: ' + (error.message || String(error)), 'danger');
        }
      });
    }
  }

  function setExperiment(id) {
    state.experiment = id || null;
    try {
      window.localStorage.setItem('ragbench.experiment', state.experiment || '');
    } catch (_error) {
      /* noop */
    }
    const select = document.getElementById('experiment-select');
    if (select) select.value = state.experiment || '';
  }

  async function renderRoute() {
    if (!state.context) return;
    const token = ++state.renderToken;
    const { path, sub, params } = dom.parseHash();
    const known = ROUTE_LABELS[path] ? path : 'overview';
    if (known !== path) {
      window.location.hash = '#/overview';
      return;
    }
    updateActiveNav();
    document.title = `RAGBench · ${ROUTE_LABELS[known]}`;
    const root = document.getElementById('page-root');
    if (!root) return;
    RB.charts.purgeRoot(root);

    if (!state.experiment && EXPERIMENT_ROUTES.has(known)) {
      root.innerHTML = noExperimentMarkup(ROUTE_LABELS[known]);
      bindNoExperiment(root);
      announce(`${ROUTE_LABELS[known]}: nessun esperimento disponibile`);
      return;
    }

    root.innerHTML = loadingMarkup();
    root.setAttribute('aria-busy', 'true');
    window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });

    const page = RB.pages[known];
    if (!page) {
      root.removeAttribute('aria-busy');
      root.innerHTML = errorMarkup(new Error(`Vista non registrata: ${known}`));
      return;
    }
    const ctx = {
      context: state.context,
      experiment: state.experiment,
      params,
      sub,
      navigate: dom.navigate,
      refreshContext: loadContext,
      setExperiment,
    };
    try {
      await page(root, ctx);
      if (token !== state.renderToken) return;
      const routeKey = `${known}|${state.experiment || ''}`;
      if (state.routeKey !== routeKey) {
        state.routeKey = routeKey;
        focusPage();
      }
      announce(`${ROUTE_LABELS[known]} caricata`);
    } catch (error) {
      if (token !== state.renderToken) return;
      root.innerHTML = errorMarkup(error);
      const retry = document.getElementById('retry-route');
      if (retry) retry.addEventListener('click', renderRoute);
    } finally {
      root.removeAttribute('aria-busy');
    }
  }

  async function loadContext() {
    try {
      const context = await RB.api.getContext();
      state.context = context;
      const experiments = Array.isArray(context.experiments) ? context.experiments : [];
      let stored = null;
      try {
        stored = window.localStorage.getItem('ragbench.experiment');
      } catch (_error) {
        stored = null;
      }
      const validStored = stored && experiments.some((item) => item.experiment_id === stored);
      const hasCurrent = state.experiment && experiments.some((item) => item.experiment_id === state.experiment);
      if (!hasCurrent) {
        state.experiment = validStored ? stored : context.selected_experiment || (experiments[0] && experiments[0].experiment_id) || null;
      }
      renderShell();
    } catch (error) {
      const app = document.getElementById('app');
      if (app) {
        app.className = 'boot-error';
        app.innerHTML = `<div class="boot-screen"><div class="boot-mark">!</div><div><strong>Backend non raggiungibile</strong><br>${dom.esc(error.message || String(error))}</div></div>`;
      }
    }
  }

  async function boot() {
    window.addEventListener('hashchange', renderRoute);
    await loadContext();
    await renderRoute();
  }

  RB.app = {
    state,
    loadContext,
    renderRoute,
    setExperiment,
    reload: async () => {
      const context = await RB.api.getContext();
      state.context = context;
      renderShell();
      await renderRoute();
    },
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
