import sys

from ragbench.experiments import chunking_study as _implementation

sys.modules[__name__] = _implementation
