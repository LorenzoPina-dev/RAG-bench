import sys

from ragbench.experiments import context_budget as _implementation

sys.modules[__name__] = _implementation
