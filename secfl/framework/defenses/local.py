"""Local gradient mechanisms. Batch clipping/noise is not a DP-SGD certificate."""
import math
import torch
from src.lifecycle import DefensePlugin
from src.registry import DEFENSES


def positive(value, name, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + ' must be finite')
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(name + ' must be ' + ('nonnegative' if allow_zero else 'positive'))
    return float(value)


@DEFENSES.register('gradient_clip')
class GradientClip(DefensePlugin):
    stages = ('gradient',)

    def __init__(self, max_norm=1.0):
        self.max_norm = positive(max_norm, 'max_norm')

    def process_gradients(self, model, context, generator):
        torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_norm, error_if_nonfinite=True)


@DEFENSES.register('gradient_noise')
class GradientNoise(DefensePlugin):
    stages = ('gradient',)

    def __init__(self, std=0.01):
        self.std = positive(std, 'std', allow_zero=True)

    def process_gradients(self, model, context, generator):
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.grad is not None:
                    noise = torch.randn(parameter.grad.shape, dtype=parameter.grad.dtype,
                                        device=parameter.grad.device, generator=generator)
                    parameter.grad.add_(noise * self.std)
