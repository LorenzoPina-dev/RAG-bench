import sys

from ragbench.integrations.llamaindex import indexing as _implementation

sys.modules[__name__] = _implementation
