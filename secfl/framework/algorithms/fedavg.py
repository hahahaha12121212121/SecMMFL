from src.registry import AGGREGATORS
from .base import validate_updates

@AGGREGATORS.register('fedavg')
class FedAvg:
    def __init__(self, **kwargs):
        pass

    def aggregate(self, updates):
        validate_updates(updates)
        total = sum(u.num_samples for u in updates)
        return {k: sum((u.state[k] * (u.num_samples / total) for u in updates))
                for k in updates[0].state}
