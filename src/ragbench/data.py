import sys

from ragbench.datasets import loader as _implementation

sys.modules[__name__] = _implementation
