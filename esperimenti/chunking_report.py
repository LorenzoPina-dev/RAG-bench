import sys

from ragbench.experiments import chunking_report as _implementation

sys.modules[__name__] = _implementation
