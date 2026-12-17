"""Aggregation-stage defense against extreme client updates."""
import math
import torch
from src.registry import AGGREGATORS, DEFENSES
from algorithms.base import validate_updates


@DEFENSES.register('trimmed_mean')
@AGGREGATORS.register('trimmed_mean')
class TrimmedMean:
    """Unweighted coordinate-wise trimmed mean, without attacker identities.

    Registered as both a defense and an aggregator because its defense operation
    replaces aggregation; the server calls it once through aggregate(updates).
    """
    stages = ('aggregation',)
    def __init__(self, trim_ratio=0.2, **kwargs):
        if not 0 <= trim_ratio < 0.5:
            raise ValueError('trim_ratio must be in [0, .5)')
        self.ratio = trim_ratio

    def aggregate(self, updates):
        validate_updates(updates)
        trim = math.floor(len(updates) * self.ratio)
        return {k: torch.sort(torch.stack([u.state[k] for u in updates]), dim=0).values[
                    trim:len(updates)-trim].mean(0) for k in updates[0].state}
