"""Inspection helpers for the cache managed by Hugging Face Datasets."""

from pathlib import Path

from datasets import config as hf_config


def dataset_cache_directory() -> Path:
    """Return Hugging Face's active datasets cache directory."""
    return Path(hf_config.HF_DATASETS_CACHE)
