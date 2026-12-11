from ragbench_rag.cli import main


def test_study_plan_lists_all_primary_configurations_without_network(capsys):
    assert main(["study", "--dataset", "both", "--plan"]) == 0
    output = capsys.readouterr().out
    assert '"dataset": "techqa"' in output
    assert '"dataset": "cuad"' in output
    assert "recursive_64_13" in output
    assert "dense_top1" in output
    assert "sparse_top20" in output
    assert "query_decomposition" in output
    assert "structured" in output
    assert "context_budget" in output
    assert "hybrid_top10_budget512" in output
    assert "Nessun dataset o modello è stato caricato" in output


def test_global_retrieval_is_rejected_by_primary_study(capsys):
    assert main([
        "study", "--dataset", "techqa", "--plan", "--retrieval-mode", "global"
    ]) == 2
    assert "vietata nello study primario" in capsys.readouterr().err



def test_study_plan_respects_custom_context_budgets(capsys):
    assert main([
        "study", "--dataset", "techqa", "--plan",
        "--phases", "context_budget",
        "--context-budgets", "768,1536",
    ]) == 0
    output = capsys.readouterr().out
    assert "hybrid_top10_budget768" in output
    assert "hybrid_top10_budget1536" in output
    assert "hybrid_top10_budget512" not in output
