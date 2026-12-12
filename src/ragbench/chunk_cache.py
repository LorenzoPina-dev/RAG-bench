import sys

from ragbench.storage import chunk_cache as _implementation

sys.modules[__name__] = _implementation
