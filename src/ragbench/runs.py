import sys

from ragbench.storage import runs as _implementation

sys.modules[__name__] = _implementation
