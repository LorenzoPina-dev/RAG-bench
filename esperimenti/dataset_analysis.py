import sys

from ragbench.experiments import dataset_analysis as _implementation

sys.modules[__name__] = _implementation
