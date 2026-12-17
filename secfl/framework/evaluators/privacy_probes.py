"""Candidate scoring is separated from member/nonmember truth in the evaluator."""
import torch
from metrics import loss_fn, membership_roc
from src.registry import PRIVACY_PROBES


@PRIVACY_PROBES.register('negative_loss')
class NegativeLoss:
    observation = 'global classifier logits and supplied candidate labels'

    def score(self, logits, candidate_labels):
        loss = loss_fn(logits, candidate_labels, reduction='none')
        if loss.ndim > 1:
            loss = loss.mean(1)
        return -loss.detach().cpu().numpy()


def evaluate_probes(probes, predict_candidates):
    """Callback supplies logits/labels; grouping truth stays in this evaluator."""
    if not probes:
        return {'status': 'disabled', 'mia_auc': None, 'mia_tpr_at_fpr_1pct': None}
    candidates = {role: predict_candidates(role) for role in ('train', 'test')}
    reports = {}
    for name, probe in probes:
        scores = {role: probe.score(*values) for role, values in candidates.items()}
        reports[name] = dict(status='complete', method=name, observation=probe.observation,
                             **membership_roc(scores['train'], scores['test']))
    # Keep legacy scalar fields for the existing negative-loss baseline.
    result = dict(reports.get('negative_loss', {}), status='complete', probes=reports)
    if 'negative_loss' in reports:
        result['method'] = 'generic_negative_loss_baseline'
    return result
