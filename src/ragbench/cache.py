import sys

from ragbench.storage import cache as _implementation

sys.modules[__name__] = _implementation
