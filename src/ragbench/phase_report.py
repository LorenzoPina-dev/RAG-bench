import sys

from ragbench.reporting import phase_report as _implementation

sys.modules[__name__] = _implementation
