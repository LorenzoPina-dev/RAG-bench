"""Configurazione pytest: rende importabili i moduli del progetto e il package."""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for path in (ROOT, SRC):
    if path not in sys.path:
        sys.path.insert(0, path)


@pytest.fixture(autouse=True)
def _isolated_ragbench_caches(tmp_path_factory, monkeypatch):
    """Keep persistent caches from leaking state across test runs."""
    cache_dir = tmp_path_factory.mktemp("ragbench-cache")
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(cache_dir / "content"))
    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(cache_dir / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(cache_dir / "embeddings"))
