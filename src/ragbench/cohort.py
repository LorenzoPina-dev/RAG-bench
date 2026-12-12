import sys

from ragbench.datasets import splitting as _implementation

sys.modules[__name__] = _implementation
