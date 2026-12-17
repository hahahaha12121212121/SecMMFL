import torch
from src.registry import ATTACKS
from src.lifecycle import AttackPlugin


@ATTACKS.register('none')
class NoAttack(AttackPlugin):
    def __init__(self, **kwargs):
        pass

    def poison_batch(self, x, y, generator):
        return x, y, 0

    def transform_update(self, local, global_state):
        return local


@ATTACKS.register('sign_flip')
class SignFlip(NoAttack):
    """Untargeted model poisoning of the delta, not the full model."""
    stages = ('upload',)
    def __init__(self, scale=5.0, **kwargs):
        if scale <= 0:
            raise ValueError('Attack scale must be positive')
        self.scale = scale

    def transform_update(self, local, global_state):
        return {k: global_state[k] - self.scale * (value - global_state[k])
                for k, value in local.items()}


@ATTACKS.register('feature_patch')
class FeaturePatch(NoAttack):
    """Targeted backdoor in one feature modality."""
    stages = ('batch',)
    def __init__(self, target=0, poison_rate=0.2, modality='image', width=2, value=6., **kwargs):
        if not 0 <= poison_rate <= 1 or width < 1 or modality not in ('image', 'text'):
            raise ValueError('Invalid feature trigger configuration')
        self.target, self.rate, self.modality = target, poison_rate, modality
        self.width, self.value = width, value

    def trigger(self, x):
        result = {k: v.clone() for k, v in x.items()}
        if self.width > result[self.modality].shape[1]:
            raise ValueError('Trigger width exceeds feature dimension')
        result[self.modality][:, :self.width] = self.value
        return result

    def poison_batch(self, x, y, generator):
        if y.ndim != 1:
            raise ValueError('feature_patch only supports single-label targets')
        selected = (torch.rand(len(y), generator=generator) < self.rate) & (y != self.target)
        result = {k: v.clone() for k, v in x.items()}
        result[self.modality][selected, :self.width] = self.value
        labels = y.clone()
        labels[selected] = self.target
        return result, labels, int(selected.sum())
