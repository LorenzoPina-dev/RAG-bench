"""Optional RAGAS evaluation and trace proxy metrics."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

def costruisci_campioni_ragas(
    domande: List[str],
    risposte: List[str],
    contesti: List[List[str]],
    riferimenti: List[str],
):
    lengths = {len(domande), len(risposte), len(contesti), len(riferimenti)}
    if len(lengths) != 1:
        raise ValueError(
            "RAGAS richiede liste allineate: domande, risposte, contesti e riferimenti "
            "devono avere la stessa lunghezza."
        )
    from ragas import EvaluationDataset, SingleTurnSample

    samples = [
        SingleTurnSample(
            user_input=q,
            response=r,
            retrieved_contexts=c,
            reference=ref if ref and str(ref).strip() else None,
        )
        for q, r, c, ref in zip(domande, risposte, contesti, riferimenti)
    ]
    return EvaluationDataset(samples=samples)

def _converti_risultato_ragas(risultato):
    scores = getattr(risultato, "scores", None)
    if not scores:
        return {}, []
    per_sample = []
    for row in scores:
        converted = {}
        for nome, valore in row.items():
            try:
                number = float(valore) if valore is not None else None
            except (TypeError, ValueError):
                number = None
            converted[nome] = number if number is not None and math.isfinite(number) else None
        per_sample.append(converted)
    nomi_metriche = sorted({
        nome for row in per_sample for nome in row
    })
    medie = {}
    for nome in nomi_metriche:
        valori = [
            row[nome]
            for row in per_sample
            if row.get(nome) is not None
            and math.isfinite(row[nome])
        ]
        medie[nome] = (
            sum(valori) / len(valori)
            if valori
            else None
        )
    return medie, per_sample

def costruisci_llm_ragas():
    import ragbench.config as config
    from instructor import Mode
    from openai import OpenAI
    from ragas.llms import llm_factory

    base_url = config.LLM_BASE_URL.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    client = OpenAI(base_url=base_url, api_key="ollama")
    return llm_factory(
        config.RAGAS_LLM_MODEL,
        provider="openai",
        client=client,
        mode=Mode.JSON,
        temperature=config.RAGAS_TEMPERATURE,
        max_tokens=config.RAGAS_MAX_TOKENS,
        reasoning_effort="none",
    )

def valuta_con_ragas(
    dataset,
    llm=None,
    embeddings=None,
    metriche: Optional[List] = None,
    batch_size: int = 4,
    raise_exceptions: bool = False,
) -> Tuple[
    Dict[str, Optional[float]],
    List[Dict[str, Optional[float]]]
]:
    import warnings

    from ragas import evaluate
    from ragas.embeddings import LlamaIndexEmbeddingsWrapper
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    try:
        answer_relevancy.strictness = 1
    except Exception:
        pass

    if embeddings is None:
        from ragbench.framework import get_embed_model

        embeddings = get_embed_model()
    llm = llm or costruisci_llm_ragas()
    campioni = getattr(dataset, "samples", [])

    has_verified_references = (
        bool(campioni)
        and all(
            getattr(sample, "reference", None)
            for sample in campioni
        )
    )
    if metriche is None:
        metriche = [
            faithfulness,
            answer_relevancy,
        ]
        if has_verified_references:
            metriche.extend([
                context_precision,
                context_recall,
                answer_correctness,
            ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        risultato = evaluate(
            dataset=dataset,
            metrics=metriche,
            llm=llm,
            embeddings=LlamaIndexEmbeddingsWrapper(embeddings),
            batch_size=batch_size,
            raise_exceptions=raise_exceptions,
            show_progress=True,
        )
    return _converti_risultato_ragas(risultato)

def calcola_metriche_ragas(
    domande: List[str],
    risposte: List[str],
    contesti: List[List[str]],
    riferimenti: List[str],
    llm=None,
    embeddings=None,
    metriche: Optional[List] = None,
    batch_size: int = 4,
) -> Tuple[
    Dict[str, Optional[float]],
    List[Dict[str, Optional[float]]]
]:
    dataset = costruisci_campioni_ragas(domande, risposte, contesti, riferimenti)
    return valuta_con_ragas(
        dataset,
        llm=llm,
        embeddings=embeddings,
        metriche=metriche,
        batch_size=batch_size,
    )

def calcola_trace_sentence_proxy(
    all_sentence_ids,
    relevant_sentence_ids,
    utilized_sentence_ids,
):
    """
    Calcola una versione sentence-level delle metriche TRACe.

    ATTENZIONE:
    Sono proxy basati sul numero di frasi, non una replica esatta
    delle metriche TRACe originali basate sulla lunghezza degli span.
    """

    D = set(all_sentence_ids)
    R = set(relevant_sentence_ids) & D
    U = set(utilized_sentence_ids) & D

    relevance = (
        len(R) / len(D)
        if D else None
    )

    utilization = (
        len(U) / len(D)
        if D else None
    )

    completeness = (
        len(R & U) / len(R)
        if R else None
    )

    return {
        "relevance_sentence_proxy": relevance,
        "utilization_sentence_proxy": utilization,
        "completeness_sentence_proxy": completeness,
        "n_context_sentences": len(D),
        "n_relevant_sentences": len(R),
        "n_utilized_sentences": len(U),
    }
