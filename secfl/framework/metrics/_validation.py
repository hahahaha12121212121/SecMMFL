"""Shared validation for offline metrics; no models or data are loaded here."""
import numpy as np
import torch


def array(value, name, ndim=None, allow_empty=False):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if ndim is not None and result.ndim != ndim:
        raise ValueError('{} must have {} dimensions'.format(name, ndim))
    if not allow_empty and not result.size:
        raise ValueError('{} must not be empty'.format(name))
    if result.dtype.kind not in 'biuf' or not np.isfinite(result).all():
        raise ValueError('{} must be finite real numbers'.format(name))
    return result


def integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError('{} must be an integer >= {}'.format(name, minimum))
    return int(value)


def fraction(value, name, open_interval=False):
    value = float(value)
    valid = 0 < value < 1 if open_interval else 0 <= value <= 1
    if not np.isfinite(value) or not valid:
        raise ValueError('{} must be in {}'.format(name, '(0, 1)' if open_interval else '[0, 1]'))
    return value


def class_ids(value, name):
    value = array(value, name, 1)
    if not np.equal(value, np.floor(value)).all() or (value < 0).any():
        raise ValueError('{} must contain nonnegative integer class IDs'.format(name))
    return value.astype(np.int64)


def predictions(value, name):
    value = array(value, name)
    if value.ndim == 2:
        return value.argmax(1)
    return class_ids(value, name)
