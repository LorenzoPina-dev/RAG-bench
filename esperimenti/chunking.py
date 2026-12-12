import sys

from ragbench.experiments import chunking as _implementation

sys.modules[__name__] = _implementation
