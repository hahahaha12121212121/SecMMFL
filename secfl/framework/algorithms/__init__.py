from .base import ClientUpdate
from .fedavg import FedAvg

__all__ = ['ClientUpdate', 'FedAvg', 'TrimmedMean']


def __getattr__(name):
    # Resolve the historical export lazily so defenses can import algorithms.base
    # without a circular import when defenses is imported first.
    if name == 'TrimmedMean':
        from defenses import TrimmedMean
        return TrimmedMean
    raise AttributeError('module %r has no attribute %r' % (__name__, name))
