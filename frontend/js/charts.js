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
    if (row.chart_label) return String(row.chart_label);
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

  const RESULT_STATUS_COLORS = {
    completed: '#16a34a',
    running: '#d97706',
    failed: '#dc2626',
    skipped: '#94a3b8',
    pending: '#64748b',
  };

  function resultLabel(row) {
    return String(row.chart_label || row.label || row.configuration_id || 'Configurazione');
  }

  function categoryIds(rows) {
    return (rows || []).map((row, index) =>
      String(row.node_id || row.configuration_id || `row-${index}`)
    );
  }

  function categoryAxis(rows, extra = {}) {
    return axis({
      tickmode: 'array',
      tickvals: categoryIds(rows),
      ticktext: (rows || []).map(resultLabel),
      automargin: true,
      ...extra,
    });
  }

  function phaseRanking(el, rows) {
    const sourceRows = rows || [];
    const annotators = [...new Set(sourceRows.flatMap((row) =>
      Object.keys(row.primary_metric_by_annotator || {})
    ))].sort();
    const hasCommon = sourceRows.some((row) => row.primary_metric != null);
    if (!hasCommon && !annotators.length) {
      if (el) el.innerHTML = '<div class="chart-empty">La metrica primaria comparirà quando saranno salvati i primi risultati della fase.</div>';
      return;
    }
    const direction = sourceRows.find((row) => row.primary_metric_direction)?.primary_metric_direction || 'max';
    const score = (row) => {
      const values = [];
      if (row.primary_metric != null) values.push(Number(row.primary_metric));
      Object.values(row.primary_metric_by_annotator || {}).forEach((item) => {
        if (item && item.value != null) values.push(Number(item.value));
      });
      if (!values.length) return direction === 'min' ? Infinity : -Infinity;
      return direction === 'min' ? Math.min(...values) : Math.max(...values);
    };
    const sorted = [...sourceRows].sort((a, b) =>
      direction === 'min' ? score(a) - score(b) : score(b) - score(a)
    );
    const labels = sorted.map(resultLabel);
    const categories = categoryIds(sorted);
    const traces = [];
    const makeTrace = (name, valueForRow) => {
      const values = sorted.map(valueForRow);
      if (!values.some((value) => value != null)) return;
      traces.push({
        type: 'bar',
        orientation: 'h',
        name,
        y: categories.slice().reverse(),
        x: values.map((value) => value == null ? null : Number(value)).reverse(),
        marker: {
          color: sorted.map((row) =>
            row.eligible === false ? '#94a3b8' : (RESULT_STATUS_COLORS[row.status] || BLUE_SOFT)
          ).reverse(),
        },
        text: values.map((value) => value == null ? '' : Number(value).toFixed(4)).reverse(),
        textposition: 'outside',
        cliponaxis: false,
        customdata: sorted.map((row) => [
          row.status || 'pending',
          row.task_count == null ? 0 : row.task_count,
          row.configuration_id || '',
          row.skip_reason || '',
        ]).reverse(),
        hovertemplate: '<b>%{y}</b><br>' + name + ': %{x:.4f}<br>Stato: %{customdata[0]}' +
          '<br>Task con metriche: %{customdata[1]}<br>Config: %{customdata[2]}' +
          '<br>%{customdata[3]}<extra></extra>',
      });
    };
    makeTrace('Gold singolo', (row) => row.primary_metric);
    annotators.forEach((annotator) => {
      makeTrace(annotator, (row) => {
        const metric = (row.primary_metric_by_annotator || {})[annotator];
        return metric ? metric.value : null;
      });
    });
    plot(el, traces, baseLayout(Math.max(260, sorted.length * 42 + 88), {
      barmode: 'group',
      margin: { l: 170, r: 50, t: 18, b: 64 },
      showlegend: true,
      legend: { orientation: 'h', y: -0.22, font: { size: 9 } },
      xaxis: axis({ title: { text: sourceRows.find((row) => row.primary_metric_label)?.primary_metric_label || 'Metrica primaria', font: { size: 10 } } }),
      yaxis: axis({
        automargin: true,
        tickmode: 'array',
        tickvals: categories.slice().reverse(),
        ticktext: labels.slice().reverse(),
        categoryorder: 'array',
        categoryarray: categories.slice().reverse(),
        tickfont: { size: 10 },
      }),
    }));
  }

  function phaseMetric(el, rows, metricKey) {
    const selected = (rows || []).map((row) => ({
      row,
      summary: (row.metrics_summary || {})[metricKey],
    })).filter((item) => item.summary && item.summary.mean != null);
    if (!selected.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Nessun valore disponibile per questa metrica nelle configurazioni selezionate.</div>';
      return;
    }
    const label = selected[0].summary.label || metricKey;
    const selectedRows = selected.map((item) => item.row);
    const categories = categoryIds(selectedRows);
    plot(el, [{
      type: 'bar',
      x: categories,
      y: selected.map((item) => Number(item.summary.mean)),
      marker: {
        color: selected.map((item) => RESULT_STATUS_COLORS[item.row.status] || BLUE_SOFT),
      },
      error_y: {
        type: 'data',
        array: selected.map((item) => Number(item.summary.std || 0)),
        visible: true,
        thickness: 1.2,
        width: 3,
      },
      text: selected.map((item) => Number(item.summary.mean).toFixed(3)),
      textposition: 'outside',
      cliponaxis: false,
      customdata: selected.map((item) => [
        item.summary.count || 0,
        item.summary.total || item.row.task_count || 0,
        item.summary.median,
        item.summary.min,
        item.summary.max,
        item.row.configuration_id || '',
      ]),
      hovertemplate: '<b>%{x}</b><br>' + label + ': %{y:.4f}' +
        '<br>Task validi: %{customdata[0]}/%{customdata[1]}' +
        '<br>Mediana: %{customdata[2]:.4f}<br>Min: %{customdata[3]:.4f}' +
        '<br>Max: %{customdata[4]:.4f}<br>Config: %{customdata[5]}<extra></extra>',
    }], baseLayout(285, {
      margin: { l: 48, r: 24, t: 18, b: 112 },
      xaxis: categoryAxis(selectedRows, { tickangle: -25 }),
      yaxis: axis({ title: { text: label, font: { size: 10 } } }),
    }));
  }

  function phaseDistribution(el, rows, metricKey) {
    const selected = (rows || []).filter((row) => {
      const summary = (row.metrics_summary || {})[metricKey];
      return summary && Array.isArray(summary.values) && summary.values.length;
    });
    if (!selected.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Distribuzione per task non disponibile: la fase non ha ancora salvato osservazioni sufficienti.</div>';
      return;
    }
    const label = ((selected[0].metrics_summary || {})[metricKey] || {}).label || metricKey;
    const categories = categoryIds(selected);
    const traces = selected.map((row) => {
      const summary = row.metrics_summary[metricKey];
      const category = categoryIds([row])[0];
      return {
        type: 'box',
        name: resultLabel(row),
        x: summary.values.map(() => category),
        y: summary.values.map(Number),
        boxpoints: 'outliers',
        jitter: 0.28,
        pointpos: 0,
        marker: { size: 3.5, color: RESULT_STATUS_COLORS[row.status] || BLUE_SOFT },
        line: { color: RESULT_STATUS_COLORS[row.status] || BLUE, width: 1.5 },
        fillcolor: 'rgba(35,77,184,0.12)',
        customdata: summary.values.map((_value, index) => [
          (summary.task_ids || [])[index] || '',
          row.configuration_id || '',
        ]),
        hovertemplate: '<b>%{fullData.name}</b><br>' + label + ': %{y:.4f}' +
          '<br>Task: %{customdata[0]}<br>Config: %{customdata[1]}<extra></extra>',
      };
    });
    plot(el, traces, baseLayout(300, {
      margin: { l: 48, r: 18, t: 18, b: 115 },
      showlegend: false,
      xaxis: axis({
        tickmode: 'array',
        tickvals: categories,
        ticktext: selected.map(resultLabel),
        tickangle: -22,
        automargin: true,
      }),
      yaxis: axis({ title: { text: label, font: { size: 10 } } }),
    }));
  }

  function chunkingPreservation(el, rows) {
    const annotators = [...new Set((rows || []).flatMap((row) =>
      Object.keys(row.annotator_metrics || {})
    ))].sort();
    const categories = categoryIds(rows);
    const metrics = [
      ['gold_span_coverage', 'Copertura gold'],
      ['gold_span_integrity', 'Integrità · unione chunk'],
      ['gold_span_integrity_single_chunk', 'Integrità · singolo chunk'],
    ];
    const traces = [];
    annotators.forEach((annotator, annotatorIndex) => {
      metrics.forEach(([key, label], metricIndex) => {
        const values = rows.map((row) =>
          (row.annotator_metrics || {})[annotator]
            ? (row.annotator_metrics[annotator][key] == null ? null : Number(row.annotator_metrics[annotator][key]))
            : null
        );
        if (values.some((value) => value != null)) {
          traces.push({
            type: 'bar',
            name: `${annotator} · ${label}`,
            x: categories,
            y: values,
            offsetgroup: `${annotator}-${metricIndex}`,
            customdata: rows.map((row) => row.configuration_id || ''),
            hovertemplate: '%{x}<br>' + annotator + ' · ' + label +
              ': %{y:.3f}<br>Config: %{customdata}<extra></extra>',
          });
        }
      });
    });
    if (!traces.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Le metriche gold per modello risposta saranno mostrate quando saranno disponibili.</div>';
      return;
    }
    plot(el, traces, baseLayout(325, {
      barmode: 'group',
      margin: { l: 48, r: 18, t: 18, b: 125 },
      showlegend: true,
      legend: { orientation: 'h', y: -0.42, font: { size: 9 } },
      xaxis: categoryAxis(rows, { tickangle: -25 }),
      yaxis: axis({ title: { text: 'Quota', font: { size: 10 } }, range: [0, 1] }),
    }));
  }

  function chunkingFragmentation(el, rows) {
    const annotators = [...new Set((rows || []).flatMap((row) =>
      Object.keys(row.annotator_metrics || {})
    ))].sort();
    const categories = categoryIds(rows);
    const metrics = [
      ['gold_sentence_fragmentation_rate', 'Frammentazione'],
      ['gold_boundary_break_rate', 'Tagli sui confini'],
    ];
    const traces = [];
    annotators.forEach((annotator) => {
      metrics.forEach(([key, label]) => {
        const values = rows.map((row) =>
          (row.annotator_metrics || {})[annotator]
            ? (row.annotator_metrics[annotator][key] == null ? null : Number(row.annotator_metrics[annotator][key]))
            : null
        );
        if (values.some((value) => value != null)) {
          traces.push({
            type: 'bar',
            name: `${annotator} · ${label}`,
            x: categories,
            y: values,
            customdata: rows.map((row) => row.configuration_id || ''),
            hovertemplate: '%{x}<br>' + annotator + ' · ' + label +
              ': %{y:.3f}<br>Config: %{customdata}<extra></extra>',
          });
        }
      });
    });
    if (!traces.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Metriche di frammentazione e confine non ancora disponibili.</div>';
      return;
    }
    plot(el, traces, baseLayout(325, {
      barmode: 'group',
      margin: { l: 48, r: 18, t: 18, b: 125 },
      showlegend: true,
      legend: { orientation: 'h', y: -0.42, font: { size: 9 } },
      xaxis: categoryAxis(rows, { tickangle: -25 }),
      yaxis: axis({ title: { text: 'Tasso', font: { size: 10 } }, range: [0, 1] }),
    }));
  }

  function chunkingStructure(el, rows) {
    if (!rows || !rows.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Statistiche strutturali non ancora disponibili.</div>';
      return;
    }
    const categories = categoryIds(rows);
    plot(el, [
      {
        type: 'bar',
        name: 'Chunk medi per task',
        x: categories,
        y: rows.map((row) => row.mean_chunks_per_task),
        marker: { color: '#0f766e' },
        hovertemplate: '%{x}<br>Chunk medi per task: %{y:.2f}<extra></extra>',
      },
      {
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Lunghezza media (token)',
        x: categories,
        y: rows.map((row) => row.mean_chunk_length),
        yaxis: 'y2',
        line: { color: '#d97706', width: 2 },
        marker: { size: 6 },
        hovertemplate: '%{x}<br>Lunghezza media: %{y:.2f} token<extra></extra>',
      },
    ], baseLayout(315, {
      margin: { l: 48, r: 58, t: 18, b: 112 },
      showlegend: true,
      legend: { orientation: 'h', y: -0.32, font: { size: 9 } },
      xaxis: categoryAxis(rows, { tickangle: -25 }),
      yaxis: axis({ title: { text: 'Chunk medi / task', font: { size: 9 } } }),
      yaxis2: axis({ title: { text: 'Token / chunk', font: { size: 9 } }, overlaying: 'y', side: 'right' }),
    }));
  }

  function chunkingRedundancy(el, rows) {
    const annotators = [...new Set((rows || []).flatMap((row) =>
      Object.keys(row.annotator_metrics || {})
    ))].sort();
    const categories = categoryIds(rows);
    const traces = [{
      type: 'bar',
      name: 'Duplicazione token sorgente',
      x: categories,
      y: rows.map((row) => row.token_duplication_rate),
      marker: { color: '#64748b' },
      hovertemplate: '%{x}<br>Duplicazione token sorgente: %{y:.3f}<extra></extra>',
    }];
    annotators.forEach((annotator) => {
      const values = rows.map((row) => {
        const metrics = (row.annotator_metrics || {})[annotator] || {};
        return metrics.gold_duplicate_rate == null ? null : Number(metrics.gold_duplicate_rate);
      });
      if (values.some((value) => value != null)) {
        traces.push({
          type: 'bar',
          name: 'Duplicazione gold · ' + annotator,
          x: categories,
          y: values,
          hovertemplate: '%{x}<br>' + annotator + ' · duplicazione gold: %{y:.3f}<extra></extra>',
        });
      }
    });
    plot(el, traces, baseLayout(315, {
      barmode: 'group',
      margin: { l: 48, r: 18, t: 18, b: 115 },
      showlegend: true,
      legend: { orientation: 'h', y: -0.34, font: { size: 9 } },
      xaxis: categoryAxis(rows, { tickangle: -25 }),
      yaxis: axis({ title: { text: 'Tasso di duplicazione', font: { size: 10 } }, range: [0, 1] }),
    }));
  }

  function phaseRuntime(el, rows, phase) {
    if (!rows || !rows.length) {
      if (el) el.innerHTML = '<div class="chart-empty">Nessuna durata disponibile.</div>';
      return;
    }
    const value = (row) => row.chunking_elapsed_s != null
      ? Number(row.chunking_elapsed_s)
      : row.execution_time_total_s != null
        ? Number(row.execution_time_total_s)
        : row.execution_time_mean_s != null
          ? Number(row.execution_time_mean_s)
          : null;
    const availableRows = rows.filter((row) => value(row) != null);
    if (!availableRows.length) {
      if (el) el.innerHTML = '<div class="chart-empty">I tempi compariranno quando saranno persistiti i relativi artefatti.</div>';
      return;
    }
    const categories = categoryIds(availableRows);
    plot(el, [{
      type: 'bar',
      x: categories,
      y: availableRows.map(value),
      marker: { color: availableRows.map((row) => RESULT_STATUS_COLORS[row.status] || BLUE_SOFT) },
      text: availableRows.map((row) => value(row).toFixed(2) + ' s'),
      textposition: 'outside',
      customdata: availableRows.map((row) => [row.status || 'pending', row.task_count || 0]),
      hovertemplate: '%{x}<br>Tempo: %{y:.2f} s<br>Stato: %{customdata[0]}' +
        '<br>Task con metriche: %{customdata[1]}<extra></extra>',
    }], baseLayout(265, {
      margin: { l: 48, r: 24, t: 18, b: 112 },
      xaxis: categoryAxis(availableRows, { tickangle: -25 }),
      yaxis: axis({ title: { text: 'Secondi', font: { size: 10 } } }),
    }));
  }

  RB.charts = {
    available,
    plot,
    purgeRoot,
    pareto,
    queryTrend,
    parallel,
    latencyBox,
    phaseRanking,
    phaseMetric,
    phaseDistribution,
    chunkingPreservation,
    chunkingFragmentation,
    chunkingStructure,
    chunkingRedundancy,
    phaseRuntime,
    rowKey,
    rowLabel,
  };
})();
