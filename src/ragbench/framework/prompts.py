import sys

from ragbench.integrations.llamaindex import prompts as _implementation

sys.modules[__name__] = _implementation
