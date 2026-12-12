import sys

from ragbench.experiments import query_processing as _implementation

sys.modules[__name__] = _implementation
