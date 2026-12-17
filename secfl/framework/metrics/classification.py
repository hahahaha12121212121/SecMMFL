import torch
from torch.nn import functional as F

def loss_fn(logits, labels, reduction='mean'):
    if labels.ndim == 2:
        return F.binary_cross_entropy_with_logits(logits, labels, reduction=reduction)
    return F.cross_entropy(logits, labels, reduction=reduction)


def classification(logits, labels):
    if labels.ndim == 1:
        prediction = logits.argmax(1)
        truth = F.one_hot(labels, logits.shape[1]).bool()
        pred = F.one_hot(prediction, logits.shape[1]).bool()
        accuracy = float((prediction == labels).float().mean())
    else:
        truth, pred = labels.bool(), logits.sigmoid() >= .5
        accuracy = None  # Multi-label exact-match accuracy is a different metric.
    tp = (truth & pred).sum(0).float()
    fp = (~truth & pred).sum(0).float()
    fn = (truth & ~pred).sum(0).float()
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    return {'accuracy': accuracy, 'macro_f1': float(f1.mean()),
            'loss': float(loss_fn(logits, labels)), 'examples': len(labels)}
