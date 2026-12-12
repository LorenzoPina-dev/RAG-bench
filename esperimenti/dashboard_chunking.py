import sys

from ragbench.experiments import dashboard_chunking as _implementation

sys.modules[__name__] = _implementation
