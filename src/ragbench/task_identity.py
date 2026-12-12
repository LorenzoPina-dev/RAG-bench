import sys

from ragbench.datasets import normalization as _implementation

sys.modules[__name__] = _implementation
