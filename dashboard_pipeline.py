"""Launcher comodo per la dashboard di ispezione pipeline.

Uso:
    uv run python dashboard_pipeline.py [--results-dir results] [--port 8051]
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from ragbench.experiments.dashboard_pipeline import main
except Exception:
    # fallback: load module directly (avoids importing ragbench.__init__)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dashboard_pipeline", SRC / "ragbench" / "experiments" / "dashboard_pipeline.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    main = mod.main


if __name__ == "__main__":
    raise SystemExit(main())
