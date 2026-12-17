"""Grouped-tie empirical ROC, shared by privacy, verification and authentication."""
import numpy as np
from ._validation import array


def score_groups(positive, negative):
    pos = array(positive, 'positive scores', 1, allow_empty=True).astype(float)
    neg = array(negative, 'negative scores', 1, allow_empty=True).astype(float)
    if not len(pos) + len(neg):
        raise ValueError('At least one score is required')
    return pos, neg


def roc_points(pos, neg):
    if not len(pos) or not len(neg):
        raise ValueError('ROC needs both positive and negative scores')
    values, inverse = np.unique(np.r_[pos, neg], return_inverse=True)
    p = np.bincount(inverse[:len(pos)], minlength=len(values))[::-1]
    n = np.bincount(inverse[len(pos):], minlength=len(values))[::-1]
    tpr = np.r_[0., np.cumsum(p) / len(pos)]
    fpr = np.r_[0., np.cumsum(n) / len(neg)]
    return fpr, tpr


def threshold_rates(pos, neg, threshold):
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError('threshold must be finite and selected outside the test set')
    tp, fp = int((pos >= threshold).sum()), int((neg >= threshold).sum())
    fn, tn = len(pos) - tp, len(neg) - fp
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'tpr': tp / len(pos) if len(pos) else None,
            'fpr': fp / len(neg) if len(neg) else None,
            'fnr': fn / len(pos) if len(pos) else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'accuracy': (tp + tn) / (len(pos) + len(neg)),
            'threshold': threshold}
