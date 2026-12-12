import sys

from ragbench.analysis import statistical_tests as _implementation

sys.modules[__name__] = _implementation
