import sys

from ragbench.evaluation.validation import ground_truth as _implementation

sys.modules[__name__] = _implementation
