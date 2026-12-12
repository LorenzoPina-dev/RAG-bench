def test_get_llm_uses_configured_context_window(monkeypatch):
    from ragbench_rag.framework import models

    captured = {}

    monkeypatch.setattr(models, "_create_ollama", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(models, "LLM_CONTEXT_WINDOW", 8192)
    monkeypatch.setattr(models, "_LLM_CACHE", None)

    models.get_llm()

    assert captured["context_window"] == 8192
