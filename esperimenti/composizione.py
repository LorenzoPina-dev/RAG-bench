import sys

from ragbench.experiments import composizione as _implementation

sys.modules[__name__] = _implementation
