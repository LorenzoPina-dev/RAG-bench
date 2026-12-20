/* Shared DOM / formatting helpers for the RAGBench workspace. */
(function () {
  const RB = (window.RB = window.RB || {});
  RB.pages = RB.pages || {};

  const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

  function esc(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => ESC_MAP[ch]);
  }

  function attr(value) {
    return esc(value == null ? '' : value);
  }

  function shortId(value, keep = 8) {
    const text = String(value == null ? '' : value);
    if (text.startsWith('sha256:')) return text.slice(7, 7 + keep);
    if (text.length <= keep + 6) return text;
    return text.slice(0, keep);
  }

  function compactConfig(value) {
    const text = String(value == null ? '' : value);
    const parts = text.split('-');
    if (parts.length > 1 && parts[0].length > 2) {
      const tail = parts[parts.length - 1];
      return parts[0].replace(/_/g, ' ') + '-' + tail.slice(0, 6);
    }
    return text.length > 24 ? text.slice(0, 21) + '...' : text;
  }

  function fmtInt(value) {
    if (value == null || value === '' || Number.isNaN(Number(value))) return '—';
    return new Intl.NumberFormat('it-IT').format(Math.round(Number(value)));
  }

  function fmtNum(value, digits = 4) {
    if (value == null || value === '' || Number.isNaN(Number(value))) return '—';
    const num = Number(value);
    const fixed = Number.isInteger(num) && digits >= 3 ? num : num;
    return new Intl.NumberFormat('it-IT', {
      minimumFractionDigits: 0,
      maximumFractionDigits: digits,
    }).format(fixed);
  }

  function fmtMetric(value) {
    if (value == null || value === '' || Number.isNaN(Number(value))) return '—';
    const num = Number(value);
    if (Math.abs(num) >= 100) return fmtInt(num);
    return new Intl.NumberFormat('it-IT', {
      minimumFractionDigits: 2,
      maximumFractionDigits: 4,
    }).format(num);
  }

  function fmtPct(value, digits = 0) {
    if (value == null || value === '' || Number.isNaN(Number(value))) return '—';
    return new Intl.NumberFormat('it-IT', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(Number(value)) + '%';
  }

  function fmtBytes(bytes) {
    if (bytes == null || Number.isNaN(Number(bytes))) return '—';
    const value = Number(bytes);
    if (value < 1024) return `${fmtInt(value)} B`;
    if (value < 1024 * 1024) return `${fmtNum(value / 1024, 1)} KB`;
    if (value < 1024 * 1024 * 1024) return `${fmtNum(value / (1024 * 1024), 1)} MB`;
    return `${fmtNum(value / (1024 * 1024 * 1024), 2)} GB`;
  }

  function fmtMs(seconds) {
    if (seconds == null || Number.isNaN(Number(seconds))) return '—';
    const ms = Number(seconds) * 1000;
    if (ms >= 1000) return `${fmtNum(ms / 1000, 2)} s`;
    return `${fmtNum(ms, 1)} ms`;
  }

  function fmtDate(value, withTime = true) {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    const opts = { day: '2-digit', month: '2-digit', year: 'numeric' };
    if (withTime) {
      opts.hour = '2-digit';
      opts.minute = '2-digit';
    }
    return new Intl.DateTimeFormat('it-IT', opts).format(date);
  }

  function fmtTime(value) {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value).slice(11, 16) || String(value);
    return new Intl.DateTimeFormat('it-IT', { hour: '2-digit', minute: '2-digit' }).format(date);
  }

  function statusLabel(status) {
    return {
      created: 'In avvio',
      completed: 'Completato',
      running: 'In corso',
      failed: 'Errore',
      skipped: 'Saltato',
      pending: 'In coda',
      error: 'Errore',
      ok: 'Pronto',
      unknown: 'Sconosciuto',
    }[status] || String(status || '—');
  }

  const STATUS_ICON = {
    completed: '✓',
    running: '●',
    failed: '!',
    skipped: '↷',
    pending: '○',
    unknown: '•',
  };

  /** Coloured status pill. variant: pill (default), inline, phase. */
  function statusBadge(status, label) {
    const key = ['completed', 'running', 'failed', 'skipped', 'pending'].includes(status)
      ? status
      : 'pending';
    const text = label || statusLabel(status);
    return `<span class="status-pill status-${key}"><span class="status-glyph">${statusIcon(key)}</span>${esc(text)}</span>`;
  }

  function statusIcon(status) {
    if (status === 'completed') return '✓';
    if (status === 'running') return '●';
    if (status === 'failed') return '!';
    if (status === 'skipped') return '↷';
    return '○';
  }

  function statusClass(status) {
    return ['completed', 'running', 'failed', 'skipped', 'pending'].includes(status)
      ? status
      : 'pending';
  }

  // Inline stroke icons used throughout the shell and cards.
  const ICONS = {
    logo: '<path d="M12 3 3.5 7.5 12 12l8.5-4.5L12 3Z"/><path d="m3.5 12 8.5 4.5 8.5-4.5"/><path d="m3.5 16.5 8.5 4.5 8.5-4.5"/>',
    workspace: '<rect x="4" y="5" width="16" height="14" rx="2"/><path d="M9 5V3h6v2"/><path d="M4 11h16"/>',
    overview: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    studio: '<path d="M9 3h6"/><path d="M10 3v6.5L4.8 18a1.8 1.8 0 0 0 1.5 2.7h11.4a1.8 1.8 0 0 0 1.5-2.7L14 9.5V3"/><path d="M8 15h8"/>',
    validation: '<path d="M4 20V4"/><path d="m4 16 5-5 4 3 6-8"/><path d="M15 6h4v4"/>',
    test: '<path d="M5 20V10"/><path d="M10 20V4"/><path d="M15 20V8"/><path d="M20 20V6"/><path d="M3 20h18"/>',
    explorer: '<path d="M4 7h10"/><path d="M4 12h16"/><path d="M4 17h7"/><circle cx="18" cy="7" r="2"/><circle cx="14" cy="17" r="2"/>',
    lineage: '<circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="12" cy="18" r="2"/><path d="M7 6h10"/><path d="m6 8 5 8"/><path d="m18 8-5 8"/>',
    comparison: '<path d="M4 6h9"/><path d="M17 6h3"/><path d="M4 12h3"/><path d="M11 12h9"/><path d="M4 18h12"/><path d="M20 18h0"/><circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    runs: '<path d="m8 5 11 7-11 7V5Z"/>',
    artifacts: '<path d="M12 3 4 7v10l8 4 8-4V7l-8-4Z"/><path d="m4 7 8 4 8-4"/><path d="M12 11v10"/>',
    settings: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1-2.8 2.8-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.6v.1h-4V21a1.7 1.7 0 0 0-1-1.6 1.7 1.7 0 0 0-1.9.3l-.1.1L4.2 17l.1-.1a1.7 1.7 0 0 0 .3-1.9A1.7 1.7 0 0 0 3 14H3v-4h.1a1.7 1.7 0 0 0 1.6-1 1.7 1.7 0 0 0-.3-1.9L4.2 7 7 4.2l.1.1a1.7 1.7 0 0 0 1.9.3A1.7 1.7 0 0 0 10 3.1V3h4v.1a1.7 1.7 0 0 0 1 1.6 1.7 1.7 0 0 0 1.9-.3l.1-.1L19.8 7l-.1.1a1.7 1.7 0 0 0-.3 1.9 1.7 1.7 0 0 0 1.6 1h.1v4H21a1.7 1.7 0 0 0-1.6 1Z"/>',
    arrowRight: '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/>',
    arrowLeft: '<path d="M19 12H5"/><path d="m11 18-6-6 6-6"/>',
    plus: '<path d="M12 5v14"/><path d="M5 12h14"/>',
    trash: '<path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="m19 6-1 14H6L5 6"/><path d="M10 11v5M14 11v5"/>',
    search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    download: '<path d="M12 3v12"/><path d="m7 11 5 5 5-5"/><path d="M4 20h16"/>',
    refresh: '<path d="M20 7v5h-5"/><path d="M4 17v-5h5"/><path d="M6.1 8a7 7 0 0 1 11.6-1L20 12"/><path d="M4 12l2.3 5a7 7 0 0 0 11.6-1"/>',
    check: '<path d="m5 12 4.5 4.5L19 7"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>',
    warning: '<path d="M12 4 3 20h18L12 4Z"/><path d="M12 10v4"/><path d="M12 17h.01"/>',
    chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  };

  function icon(name, cls = '') {
    const body = ICONS[name] || ICONS.info;
    return `<svg class="svg-icon ${cls}" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
  }

  function arrowButton(label, attrs = '', cls = 'btn btn-secondary') {
    return `<button class="${cls}" ${attrs}>${esc(label)} ${icon('arrowRight', 'btn-arrow')}</button>`;
  }

  function emptyState(title, message, actionHtml = '', iconName = 'search') {
    return `<div class="empty-block">
      <div class="empty-icon">${icon(iconName)}</div>
      <h3>${esc(title)}</h3>
      <p>${esc(message)}</p>
      ${actionHtml}
    </div>`;
  }

  function pageHeading({ eyebrow, title, description, actions = '' }) {
    return `<div class="bench-page-heading page-heading">
      <div class="page-heading-copy">
        <div class="bench-eyebrow">${esc(eyebrow)}</div>
        <h2>${esc(title)}</h2>
        <p>${esc(description)}</p>
      </div>
      ${actions ? `<div class="bench-page-actions">${actions}</div>` : ''}
    </div>`;
  }

  function chip(text, cls = '') {
    return `<span class="info-chip ${cls}">${esc(text)}</span>`;
  }

  function metricLine(label, value) {
    return `<div class="metric-line"><span class="metric-line-label">${esc(label)}</span><span class="metric-line-value">${esc(value)}</span></div>`;
  }

  function toast(message, tone = 'info') {
    let host = document.getElementById('toast-host');
    if (!host) {
      host = document.createElement('div');
      host.id = 'toast-host';
      host.setAttribute('aria-live', 'polite');
      document.body.appendChild(host);
    }
    const item = document.createElement('div');
    item.className = `toast toast-${tone}`;
    item.setAttribute('role', tone === 'danger' ? 'alert' : 'status');

    const text = document.createElement('span');
    text.className = 'toast-message';
    text.textContent = message;

    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'toast-close';
    close.setAttribute('aria-label', 'Chiudi notifica');
    close.textContent = '×';

    let timer = null;
    const dismiss = () => {
      if (timer) window.clearTimeout(timer);
      item.classList.remove('is-visible');
      window.setTimeout(() => item.remove(), 280);
    };
    close.addEventListener('click', dismiss);

    item.appendChild(text);
    item.appendChild(close);
    host.appendChild(item);
    window.setTimeout(() => item.classList.add('is-visible'), 20);
    timer = window.setTimeout(dismiss, 5200);
  }

  function parseHash() {
    const raw = (window.location.hash || '#/overview').replace(/^#\/?/, '');
    const [pathPart, queryPart = ''] = raw.split('?');
    const segments = pathPart.split('/').filter(Boolean);
    const params = {};
    if (queryPart) {
      new URLSearchParams(queryPart).forEach((value, key) => {
        params[key] = value;
      });
    }
    return { path: segments[0] || 'overview', sub: segments[1] || '', params };
  }

  function navigate(path, params = {}) {
    const search = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v != null && v !== '') search.set(k, v);
    });
    const query = search.toString();
    window.location.hash = `#/${path}${query ? '?' + query : ''}`;
  }

  function setBusy(button, busy, text) {
    if (!button) return;
    if (busy) {
      button.dataset.originalHtml = button.innerHTML;
      button.disabled = true;
      button.innerHTML = `<span class="spinner"></span>${esc(text || 'Caricamento...')}`;
    } else {
      button.disabled = false;
      if (button.dataset.originalHtml) {
        button.innerHTML = button.dataset.originalHtml;
        delete button.dataset.originalHtml;
      }
    }
  }

  function debounce(fn, wait = 220) {
    let timer = null;
    return (...args) => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => fn(...args), wait);
    };
  }

  function renderKeyValues(entries, limit = 12) {
    return entries
      .slice(0, limit)
      .map(([key, value]) => metricLine(key, formatAny(value)))
      .join('');
  }

  function formatAny(value) {
    if (value == null) return '—';
    if (typeof value === 'number') return fmtMetric(value);
    if (typeof value === 'boolean') return value ? 'sì' : 'no';
    if (Array.isArray(value)) return value.map((item) => formatAny(item)).join(', ');
    if (typeof value === 'object') return JSON.stringify(value);
    return String(value);
  }

  RB.dom = {
    esc,
    attr,
    shortId,
    compactConfig,
    fmtInt,
    fmtNum,
    fmtMetric,
    fmtPct,
    fmtBytes,
    fmtMs,
    fmtDate,
    fmtTime,
    statusLabel,
    statusBadge,
    statusIcon,
    statusClass,
    icon,
    emptyState,
    pageHeading,
    chip,
    metricLine,
    toast,
    parseHash,
    navigate,
    setBusy,
    debounce,
    renderKeyValues,
    formatAny,
    arrowButton,
  };
})();
