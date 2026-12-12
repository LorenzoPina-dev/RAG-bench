"""Compatibility entry points for the focused pipeline modules."""

from ragbench.pipeline.context import seleziona_con_budget_contesto
from ragbench.pipeline.evaluation import config_dict_run, valuta_su_dataset
from ragbench.pipeline.evidence import diagnostiche_evidenza
from ragbench.pipeline.executor import PipelineRAG
from ragbench.pipeline.types import ConfigEsperimento, EsitoPipeline

__all__ = [
    "ConfigEsperimento",
    "EsitoPipeline",
    "PipelineRAG",
    "config_dict_run",
    "diagnostiche_evidenza",
    "seleziona_con_budget_contesto",
    "valuta_su_dataset",
]
