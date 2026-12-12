import sys

from ragbench.reporting import generator as _implementation

sys.modules[__name__] = _implementation
