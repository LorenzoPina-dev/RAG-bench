def test_get_llm_uses_configured_context_window(monkeypatch):
    import framework_base

    captured = {}

    class FakeOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(framework_base, "Ollama", FakeOllama)
    monkeypatch.setattr(framework_base, "LLM_CONTEXT_WINDOW", 8192, raising=False)
    monkeypatch.setattr(framework_base, "_LLM_CACHE", None)

    framework_base.get_llm()

    assert captured["context_window"] == 8192
