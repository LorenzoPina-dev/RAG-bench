/* Plotly chart helpers (plotly.js is vendored locally in frontend/vendor). */
(function () {
  const RB = (window.RB = window.RB || {});
  const INK = '#172640';
  const MUTED = '#70819b';
  const GRID = '#e8eef6';
  const BLUE = '#234db8';
  const BLUE_SOFT = '#9db7f5';
  const SERIES = ['#234db8', '#6c87b8', '#91a7d6', '#c0cde5', '#375e9e'];

  function available() {
    return typeof window.Plotly !== 'undefined';
  }

  function baseLayout(height, extra = {}) {
    return {
      height,
      margin: { l: 38, r: 14, t: 10, b: 34 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { family: 'Inter, ui-sans-serif, system-ui, sans-serif', size: 10, color: MUTED },
      hoverlabel: {
        bgcolor: '#172640',
        bordercolor: '#172640',
        font: { color: '#ffffff', size: 11, family: 'Inter, sans-serif' },
      },
      showlegend: false,
      ...extra,
    };
  }

  function axis(extra = {}) {
    return {
      gridcolor: GRID,
      zeroline: false,
      linecolor: GRID,
      tickfont: { size: 9.5, color: MUTED },
      automargin: true,
      ...extra,
    };
  }

  function plot(el, traces, layout, config) {
    if (!el) return;
    if (!available()) {
      el.innerHTML = '<div class="chart-missing">Plotly non disponibile.</div>';
      return;
    }
    const finalConfig = {
      displayModeBar: false,
      responsive: true,
      locale: 'it',
      ...config,
    };
    window.Plotly.newPlot(el, traces, layout, finalConfig).catch(() => {});
  }

  function purgeRoot(root) {
    if (!root || !available()) return;
    root.querySelectorAll('.js-plotly-plot').forEach((node) => {
      try {
        window.Plotly.purge(node);
      } catch (_error) {
        /* noop */
      }
    });
  }

  function rowLabel(row) {
    const chunker = row.chunker || 'chunking';
    const retriever = row.retriever || 'retriever';
    return `${chunker} / ${retriever}`;
  }

  function rowKey(row) {
    return `${row.chunking_configuration_id || row.chunker || ''}|${row.retrieval_configuration_id || row.retriever || ''}`;
  }

  function pareto(el, rows, metric, selectedKey) {
    if (!rows || !rows.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Nessun dato di validazione disponibile.</div>';
      return;
    }
    const metricKey = metric === 'ndcg' ? 'ndcg' : 'recall';
    const points = rows.map((row, index) => ({
      x: Number(row.latency_s || 0) * 1000,
      y: Number(row[metricKey]),
      label: rowLabel(row),
      key: rowKey(row),
      idx: index,
    }));
    const selectedIdx = points.findIndex((p) => p.key === selectedKey);
    const colors = points.map((p, i) =>
      selectedKey ? (i === selectedIdx ? BLUE : '#7d97c9') : SERIES[i % SERIES.length]
    );
    const sizes = points.map((p, i) =>
      selectedKey && i !== selectedIdx ? 8 : 10
    );

    // Non-dominated frontier (min latency, max metric).
    const sorted = [...points].sort((a, b) => a.x - b.x || b.y - a.y);
    const frontier = [];
    let best = -Infinity;
    sorted.forEach((point) => {
      if (point.y > best) {
        frontier.push(point);
        best = point.y;
      }
    });

    const traces = [];
    if (frontier.length > 1) {
      traces.push({
        x: frontier.map((p) => p.x),
        y: frontier.map((p) => p.y),
        mode: 'lines',
        line: { color: BLUE, width: 1.6, dash: 'dash' },
        hoverinfo: 'skip',
      });
    }
    traces.push({
      x: points.map((p) => p.x),
      y: points.map((p) => p.y),
      mode: 'markers+text',
      text: points.map((p) => (p.idx === selectedIdx ? p.label : '')),
      textposition: 'top center',
      textfont: { size: 9, color: BLUE },
      cliponaxis: false,
      marker: {
        size: sizes,
        color: colors,
        line: { color: '#ffffff', width: 1 },
      },
      customdata: points.map((p) => [p.label, p.x, p.y]),
      hovertemplate: '<b>%{customdata[0]}</b><br>Latenza: %{customdata[1]:.2f} ms<br>' +
        (metricKey === 'ndcg' ? 'nDCG@10' : 'Recall@10') +
        ': %{customdata[2]:.4f}<extra></extra>',
    });

    const layout = baseLayout(210, {
      margin: { l: 44, r: 18, t: 16, b: 40 },
      xaxis: axis({
        title: { text: 'Latenza media retrieval (ms)', font: { size: 9.5, color: MUTED } },
        tickformat: '.1f',
      }),
      yaxis: axis({
        title: { text: metricKey === 'ndcg' ? 'nDCG@10' : 'Recall@10', font: { size: 9.5, color: MUTED } },
        tickformat: '.2f',
      }),
    });
    plot(el, traces, layout);
  }

  function queryTrend(el, row) {
    if (!row) {
      if (el) el.innerHTML = '<div class="chart-empty">Seleziona una configurazione.</div>';
      return;
    }
    const metrics = (row.query_metrics || []).slice();
    if (!metrics.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Nessun dettaglio per query persistito.</div>';
      return;
    }
    const x = metrics.map((_m, i) => i + 1);
    const labels = metrics.map((m) => String(m.query_id || '').slice(0, 10));
    const traces = [
      {
        x,
        y: metrics.map((m) => Number(m.recall)),
        mode: 'lines+markers',
        name: 'Recall@10',
        line: { color: BLUE, width: 2 },
        marker: { size: 4, color: BLUE },
        customdata: labels,
        hovertemplate: 'Query %{x} · %{customdata}<br>Recall: %{y:.3f}<extra></extra>',
      },
      {
        x,
        y: metrics.map((m) => Number(m.ndcg)),
        mode: 'lines+markers',
        name: 'nDCG@10',
        line: { color: BLUE_SOFT, width: 1.8 },
        marker: { size: 3.5, color: BLUE_SOFT },
        customdata: labels,
        hovertemplate: 'Query %{x} · %{customdata}<br>nDCG: %{y:.3f}<extra></extra>',
      },
    ];
    const layout = baseLayout(190, {
      margin: { l: 36, r: 12, t: 8, b: 42 },
      showlegend: true,
      legend: {
        orientation: 'h',
        y: -0.28,
        x: 0,
        font: { size: 9 },
        bgcolor: 'rgba(0,0,0,0)',
      },
      xaxis: axis({ title: { text: 'Query valutate', font: { size: 9, color: MUTED } }, dtick: 4 }),
      yaxis: axis({ rangemode: 'tozero', tickformat: '.2f' }),
    });
    plot(el, traces, layout, { displaylogo: false });
  }

  function parallel(el, rows, metric) {
    if (!rows || !rows.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Nessun dato disponibile.</div>';
      return;
    }
    const metricKey = metric === 'ndcg' ? 'ndcg' : 'recall';
    const values = rows.map((row) => ({
      key: rowKey(row),
      label: rowLabel(row),
      recall: Number(row.recall),
      ndcg: Number(row.ndcg),
      latency: Number(row.latency_s || 0) * 1000,
    }));
    const max = (key) => Math.max(...values.map((v) => v[key]), 1e-12);
    const min = (key) => Math.min(...values.map((v) => v[key]));
    const nR = max('recall');
    const nN = max('ndcg');
    const latMin = min('latency');
    const latMax = max('latency');
    const normLat = (v) => (latMax === latMin ? 1 : 1 - (v - latMin) / (latMax - latMin));

    const categories = [metricKey === 'ndcg' ? 'nDCG' : 'Recall', 'nDCG', 'Latenza ↓'];
    const traces = values.map((v, index) => ({
      x: categories,
      y: [v.recall / nR, v.ndcg / nN, normLat(v.latency)],
      mode: 'lines+markers',
      name: v.label,
      line: { color: SERIES[index % SERIES.length], width: 1.8 },
      marker: { size: 5, color: SERIES[index % SERIES.length] },
      customdata: [
        [`${(v.recall * 100).toFixed(1)}%`, ''],
        [`${(v.ndcg * 100).toFixed(1)}%`, ''],
        [`${v.latency.toFixed(2)} ms`, ''],
      ],
      hovertemplate: '<b>%{fullData.name}</b><br>%{x}: %{customdata[0]}<extra></extra>',
    }));
    const layout = baseLayout(190, {
      margin: { l: 20, r: 14, t: 8, b: 40 },
      showlegend: true,
      legend: {
        orientation: 'h',
        y: -0.28,
        x: 0,
        font: { size: 8.5 },
        bgcolor: 'rgba(0,0,0,0)',
      },
      xaxis: axis({ type: 'category' }),
      yaxis: axis({ range: [0, 1.08], showticklabels: false, gridcolor: GRID }),
    });
    plot(el, traces, layout);
  }

  function latencyBox(el, rows) {
    if (!rows || !rows.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Nessun dato di latenza per query.</div>';
      return;
    }
    const groups = new Map();
    rows.forEach((row) => {
      const metrics = row.query_metrics || [];
      if (!metrics.length) return;
      const name = rowLabel(row);
      const values = metrics.map((m) => Number(m.latency_s || 0) * 1000);
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(...values);
    });
    if (!groups.size) {
      if (el) el.innerHTML = '<div class="chart-empty">Nessuna latenza per query persistita.</div>';
      return;
    }
    const colors = ['#dbe5fb', '#c1d2f7', '#a8c0f4', '#8eaef0', '#749cea'];
    const traces = [];
    let idx = 0;
    groups.forEach((values, name) => {
      traces.push({
        y: values,
        name,
        type: 'box',
        orientation: 'h',
        boxpoints: false,
        boxmean: true,
        line: { color: BLUE, width: 1.4 },
        fillcolor: colors[idx % colors.length],
        hovertemplate: '<b>' + name + '</b><br>%{y:.2f} ms<extra></extra>',
      });
      idx += 1;
    });
    const layout = baseLayout(190, {
      margin: { l: 92, r: 14, t: 8, b: 32 },
      showlegend: false,
      xaxis: axis({
        title: { text: 'Latenza (ms)', font: { size: 9, color: MUTED } },
        tickformat: '.1f',
      }),
      yaxis: axis({ automargin: false, tickfont: { size: 9.5, color: MUTED } }),
    });
    plot(el, traces, layout);
  }

  RB.charts = {
    available,
    plot,
    purgeRoot,
    pareto,
    queryTrend,
    parallel,
    latencyBox,
    rowKey,
    rowLabel,
  };
})();
