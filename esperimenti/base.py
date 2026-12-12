import sys

from ragbench.experiments import base as _implementation

sys.modules[__name__] = _implementation
