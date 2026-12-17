import numpy as np
from ._binary import score_groups, roc_points, threshold_rates
from ._validation import fraction

def membership_roc(member_scores, nonmember_scores, fpr_limit=.01):
    """Exact empirical ROC with grouped ties; higher scores predict membership."""
    pos, neg = score_groups(member_scores, nonmember_scores)
    fpr_limit = fraction(fpr_limit, 'fpr_limit')
    fpr, tpr = roc_points(pos, neg)
    integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return {'mia_auc': float(integrate(tpr, fpr)),
            'mia_tpr_at_fpr': float(tpr[fpr <= fpr_limit].max()),
            'mia_fpr_limit': fpr_limit,
            'mia_tpr_at_fpr_1pct': float(tpr[fpr <= .01].max()),
            'mia_member_count': len(pos), 'mia_nonmember_count': len(neg),
            'mia_fpr_resolution': 1. / len(neg),
            'mia_operating_point': 'empirical ROC; not a validation-calibrated deployed threshold'}


def membership_at_threshold(member_scores, nonmember_scores, *, threshold):
    """Evaluate a preselected threshold; higher scores mean membership.

    Unlike an ROC operating point this does not choose a threshold on test data.
    Empty classes yield null rates for that class, never fabricated zeros.
    """
    pos, neg = score_groups(member_scores, nonmember_scores)
    return {'mia_' + key: value for key, value in threshold_rates(pos, neg, threshold).items()}
