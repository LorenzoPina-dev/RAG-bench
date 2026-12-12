"""Compatibility namespace for applications importing ``ragbench_rag``."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from types import ModuleType

import ragbench as _ragbench

__all__ = _ragbench.__all__


def __getattr__(name: str):
    return getattr(_ragbench, name)


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module: ModuleType) -> None:
        sys.modules[module.__spec__.name] = module


class _AliasFinder(importlib.abc.MetaPathFinder):
    prefix = "ragbench_rag."

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(self.prefix):
            return None
        canonical = "ragbench." + fullname[len(self.prefix) :]
        try:
            target_spec = importlib.util.find_spec(canonical)
        except ModuleNotFoundError:
            return None
        if target_spec is None:
            return None
        is_package = target_spec.submodule_search_locations is not None
        return importlib.util.spec_from_loader(
            fullname, _AliasLoader(canonical), is_package=is_package
        )


sys.meta_path.insert(0, _AliasFinder())
