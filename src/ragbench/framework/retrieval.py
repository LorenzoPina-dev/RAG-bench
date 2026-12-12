import sys

from ragbench.integrations.llamaindex import retrieval as _implementation

sys.modules[__name__] = _implementation
