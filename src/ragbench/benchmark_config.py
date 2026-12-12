"""Compatibility imports for the configuration API in :mod:`ragbench.core`."""

import sys

from ragbench.core import configuration as _implementation

sys.modules[__name__] = _implementation
