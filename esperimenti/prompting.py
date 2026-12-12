import sys

from ragbench.experiments import prompting as _implementation

sys.modules[__name__] = _implementation
