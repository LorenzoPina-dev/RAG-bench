import sys

from ragbench.datasets import validation as _implementation

sys.modules[__name__] = _implementation
