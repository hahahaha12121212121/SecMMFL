"""Server-side clipping of submitted model deltas relative to the global model."""
from dataclasses import replace
import torch
from algorithms.base import validate_updates
from src.lifecycle import DefensePlugin
from src.registry import DEFENSES
from .local import positive


@DEFENSES.register('update_clip')
class UpdateClip(DefensePlugin):
    stages = ('filter',)

    def __init__(self, max_norm=1.0):
        self.max_norm = positive(max_norm, 'max_norm')

    def filter_updates(self, updates, global_state, context):
        validate_updates(updates)
        result = []
        for update in updates:
            deltas = {k: value - global_state[k] for k, value in update.state.items()}
            norm = torch.cat([v.reshape(-1) for v in deltas.values()]).norm()
            factor = min(1.0, self.max_norm / max(float(norm), 1e-12))
            result.append(replace(update, state={k: global_state[k] + factor * delta
                                                for k, delta in deltas.items()}))
        return result
