import sys

from ragbench.experiments import reranking as _implementation

sys.modules[__name__] = _implementation
