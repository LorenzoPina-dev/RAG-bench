import sys

from ragbench.experiments import retrieval as _implementation

sys.modules[__name__] = _implementation
