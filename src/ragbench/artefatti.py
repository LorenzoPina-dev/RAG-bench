import sys

from ragbench.storage import artifacts as _implementation

sys.modules[__name__] = _implementation
