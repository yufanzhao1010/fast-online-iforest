"""fast-oif: a fast implementation of Online Isolation Forest.

Public API:
    FastOnlineIForest        - the optimized implementation (Phase 2+;
                               currently aliases the reference oracle)
    ReferenceOnlineIForest   - slow, obviously-correct oracle
"""

from .forest import FastOnlineIForest
from .reference import ReferenceOnlineIForest

__all__ = ["FastOnlineIForest", "ReferenceOnlineIForest"]
__version__ = "0.1.0"
