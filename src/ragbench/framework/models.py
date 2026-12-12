import sys

from ragbench.integrations.llamaindex import models as _implementation

sys.modules[__name__] = _implementation
