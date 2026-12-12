"""Compatibility exports for metrics; canonical code lives in evaluation.metrics."""

import sys

from ragbench.evaluation import metrics as _implementation

sys.modules[__name__] = _implementation
