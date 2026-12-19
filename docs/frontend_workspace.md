# Frontend workspace and experimental protocol

The supported interactive workspace is the standalone FastAPI + JavaScript
application in `frontend/`. It replaces the former Dash dashboards.

Start it from the repository root:

```powershell
uv sync --extra frontend
uv run python frontend/server.py --results-dir results/experiments --config-dir configs --port 8070
```

The workspace has four primary areas:

1. **Dataset** profiles the chosen RAGBench subset and split, including corpus
   structure and gold annotation coverage.
2. **Esperimenti** lets the user select candidate configurations and launch a
   staged validation run.
3. **Avanzamento** polls the experiment store and reports configuration state,
   phase progress, logs and errors.
4. **Risultati** compares persisted validation metrics. Confirmation/Test
   remains a separate protocol step and is not used to tune configurations.

The backend execution/progress helpers live in
`src/ragbench/experiments/runtime.py`; Dash presentation code is not required
to run the frontend.

For the scientific assumptions and selection protocol, see
[experimental_protocol.md](experimental_protocol.md).
