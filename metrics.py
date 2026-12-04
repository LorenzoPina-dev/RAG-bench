import glob
import math
import os
import time
import warnings
from typing import Any, Dict, List, Optional

import psutil

from llama_index.core.schema import NodeWithScore

from data import estrai_relevant_ids as _estrai_relevant_ids

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from instructor import Mode
    from openai import OpenAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LlamaIndexEmbeddingsWrapper
    from ragas.llms import llm_factory
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

import config

try:
    answer_relevancy.strictness = 1
except Exception:
    pass


# ============================================================
# 1. METRICHE DI RETRIEVAL
# ============================================================

def deduplica_ids(retrieved_ids: List[str]) -> List[str]:
    seen = set()
    unique = []
    for rid in retrieved_ids:
        if rid and rid not in seen:
            seen.add(rid)
            unique.append(rid)
    return unique


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if k <= 0:
        return 0.0
    retrieved_k = deduplica_ids(retrieved_ids)[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for rid in retrieved_k if rid in relevant_set)
    return hits / k


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    retrieved_k = set(deduplica_ids(retrieved_ids)[:k])
    hits = sum(1 for rid in relevant_ids if rid in retrieved_k)
    return hits / len(set(relevant_ids))


def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    relevant_set = set(relevant_ids)
    for rank, rid in enumerate(deduplica_ids(retrieved_ids), 1):
        if rid in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    relevant_set = set(relevant_ids)
    retrieved_k = deduplica_ids(retrieved_ids)[:k]
    dcg = 0.0
    for rank, rid in enumerate(retrieved_k, 1):
        if rid in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)
    num_relevant_in_k = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, num_relevant_in_k + 1))
    return dcg / idcg if idcg > 0 else 0.0


def calcola_metriche_retrieval(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
) -> Dict[str, float]:
    return {
        "precision": precision_at_k(retrieved_ids, relevant_ids, k),
        "recall": recall_at_k(retrieved_ids, relevant_ids, k),
        "mrr": mrr(retrieved_ids, relevant_ids),
        "ndcg": ndcg_at_k(retrieved_ids, relevant_ids, k),
    }


def estrai_relevant_ids(
    sample: Dict[str, Any], question_idx: int, nodes: Optional[List] = None
) -> List[str]:
    return _estrai_relevant_ids(sample, question_idx, nodes=nodes)


def estrai_retrieved_ids(
    nodes: List[NodeWithScore],
    deduplica: bool = True,
) -> List[str]:
    ids = []
    for node in nodes:
        metadata = node.node.metadata
        chunk_id = metadata.get("chunk_id")
        if chunk_id:
            ids.append(chunk_id)
        else:
            ids.append(metadata.get("doc_id", ""))
    return deduplica_ids(ids) if deduplica else ids


# ============================================================
# 2. METRICHE RAGAS
# ============================================================

def costruisci_campioni_ragas(
    domande: List[str],
    risposte: List[str],
    contesti: List[List[str]],
    riferimenti: List[str],
) -> EvaluationDataset:
    samples = [
        SingleTurnSample(
            user_input=q,
            response=r,
            retrieved_contexts=c,
            reference=ref,
        )
        for q, r, c, ref in zip(domande, risposte, contesti, riferimenti)
    ]
    return EvaluationDataset(samples=samples)


def _converti_risultato_ragas(risultato) -> Dict[str, float]:
    scores = getattr(risultato, "scores", None)
    if not scores:
        return {}
    metriche = scores[0].keys()
    risultato_medio = {}
    for nome in metriche:
        valori = []
        for sample in scores:
            valore = sample.get(nome)
            if isinstance(valore, (int, float)) and not math.isnan(float(valore)):
                valori.append(float(valore))
        risultato_medio[nome] = sum(valori) / len(valori) if valori else float("nan")
    return risultato_medio


def costruisci_llm_ragas():
    base_url = config.LLM_BASE_URL.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    client = OpenAI(base_url=base_url, api_key="ollama")
    return llm_factory(
        config.LLM_MODEL,
        provider="openai",
        client=client,
        mode=Mode.JSON,
        temperature=config.RAGAS_TEMPERATURE,
        max_tokens=config.RAGAS_MAX_TOKENS,
        reasoning_effort="none",
    )


def valuta_con_ragas(
    dataset: EvaluationDataset,
    llm=None,
    embeddings=None,
    metriche: Optional[List] = None,
    batch_size: int = 4,
    raise_exceptions: bool = False,
) -> Dict[str, float]:
    from framework_base import Settings

    llm = llm or costruisci_llm_ragas()
    embeddings = embeddings or Settings.embed_model
    metriche = metriche or [
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
        answer_correctness,
    ]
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
) -> Dict[str, float]:
    dataset = costruisci_campioni_ragas(domande, risposte, contesti, riferimenti)
    return valuta_con_ragas(
        dataset,
        llm=llm,
        embeddings=embeddings,
        metriche=metriche,
        batch_size=batch_size,
    )


# ============================================================
# 3. METRICHE DI PERFORMANCE
# ============================================================

class ProfilerPerformance:
    def __init__(self, gpu_index: Optional[int] = None):
        self.process = psutil.Process(os.getpid())
        self.gpu_tipo, self.gpu_path, self.gpu_handle = self._init_gpu(gpu_index)
        self.latenze: List[float] = []
        self.cpu_percentuali: List[float] = []
        self.ram_mb: List[float] = []
        self.gpu_memoria_mb: List[float] = []

    @staticmethod
    def _init_gpu(gpu_index: Optional[int]):
        try:
            import pynvml

            pynvml.nvmlInit()
            idx = gpu_index or 0
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            return "nvidia", None, handle
        except Exception:
            pass

        candidates = []
        for path in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
            try:
                total = int(open(path).read().strip())
                candidates.append((total, path))
            except Exception:
                continue
        if candidates:
            total, total_path = max(candidates)
            used_path = total_path.replace("mem_info_vram_total", "mem_info_vram_used")
            return "amd", used_path, None
        return None, None, None

    def _gpu_mem(self) -> float:
        if self.gpu_tipo == "nvidia":
            try:
                import pynvml

                return pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle).used / (1024**2)
            except Exception:
                return 0.0
        if self.gpu_tipo == "amd":
            try:
                return int(open(self.gpu_path).read().strip()) / (1024**2)
            except Exception:
                return 0.0
        return 0.0

    def _ram(self) -> float:
        return self.process.memory_info().rss / (1024**2)

    def inizia(self):
        self._t0 = time.perf_counter()
        self.process.cpu_percent(interval=None)
        self._ram0 = self._ram()
        self._gpu0 = self._gpu_mem()

    def termina(self):
        latenza = time.perf_counter() - self._t0
        cpu = self.process.cpu_percent(interval=None)
        ram = self._ram() - self._ram0
        gpu = self._gpu_mem() - self._gpu0
        self.latenze.append(latenza)
        self.cpu_percentuali.append(cpu)
        self.ram_mb.append(ram)
        self.gpu_memoria_mb.append(gpu)

    def riepilogo(self) -> Dict[str, float]:
        def media(lst):
            return sum(lst) / len(lst) if lst else 0.0

        return {
            "latenza_media_s": media(self.latenze),
            "latenza_max_s": max(self.latenze) if self.latenze else 0.0,
            "latenza_min_s": min(self.latenze) if self.latenze else 0.0,
            "cpu_medio_pct": media(self.cpu_percentuali),
            "ram_delta_media_mb": media(self.ram_mb),
            "gpu_memoria_delta_media_mb": media(self.gpu_memoria_mb),
            "gpu_memoria_media_mb": self._gpu_mem(),
            "gpu_tipo": self.gpu_tipo or "none",
        }
