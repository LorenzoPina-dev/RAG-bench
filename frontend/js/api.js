/* Thin JSON client for the FastAPI backend in frontend/server.py. */
(function () {
  const RB = (window.RB = window.RB || {});

  async function request(path, options = {}, timeoutMs = 15000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let response;
    try {
      response = await fetch(path, {
        headers: { Accept: 'application/json', ...(options.headers || {}) },
        signal: controller.signal,
        ...options,
      });
    } catch (err) {
      if (err && err.name === 'AbortError') {
        throw new Error(`Timeout richiesta (${path})`);
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
    let body = null;
    const text = await response.text();
    if (text) {
      try {
        body = JSON.parse(text);
      } catch (_error) {
        body = text;
      }
    }
    if (!response.ok) {
      const detail = body && typeof body === 'object' ? body.detail : body;
      const error = new Error(detail || `Richiesta fallita (${response.status})`);
      error.status = response.status;
      throw error;
    }
    return body;
  }

  function query(params) {
    const search = new URLSearchParams();
    Object.entries(params || {}).forEach(([key, value]) => {
      if (value != null && value !== '') search.set(key, value);
    });
    const text = search.toString();
    return text ? `?${text}` : '';
  }

  RB.api = {
    request,
    getContext: () => request('/api/context'),
    getOverview: (experiment) => request('/api/overview' + query({ experiment })),
    getStudio: () => request('/api/studio'),
    getDatasetAnalysis: (subset, role, samples) =>
      request('/api/dataset-analysis' + query({ subset, role, samples }), {}, 180000),
    getDatasetTask: (subset, role, samples, taskId) =>
      request('/api/dataset-task' + query({ subset, role, samples, task_id: taskId }), {}, 45000),
    getValidation: (experiment, metric) => request('/api/validation' + query({ experiment, metric })),
    getTestResults: () => request('/api/test-results'),
    getLineage: (experiment) => request('/api/lineage' + query({ experiment })),
    getExplorer: (experiment, nodeId) => request('/api/explorer' + query({ experiment, node_id: nodeId })),
    getFlow: (experiment, sequenceId, taskId) =>
      request('/api/flow' + query({ experiment, sequence_id: sequenceId, task_id: taskId }), {}, 180000),
    getRuns: (experiment) => request('/api/runs' + query({ experiment })),
    getArtifacts: (experiment, q) => request('/api/artifacts' + query({ experiment, q })),
    getArtifact: (experiment, artifactId, download = false) =>
      request('/api/artifact' + query({ experiment, artifact_id: artifactId, download: download ? 'true' : '' })),
    getSettings: () => request('/api/settings'),
    startRun: (payload) =>
      request('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
    artifactDownloadUrl: (experiment, artifactId) =>
      '/api/artifact' + query({ experiment, artifact_id: artifactId, download: 'true' }),
  };
})();
