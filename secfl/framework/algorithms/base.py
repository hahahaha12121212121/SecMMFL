from dataclasses import dataclass
from typing import Dict
import torch

@dataclass
class ClientUpdate:
    client_id: int
    num_samples: int
    state: Dict[str, torch.Tensor]
    payload_type: str = 'model_state'
    modalities: tuple = ('image', 'text')
    local_keys: tuple = ()


def validate_updates(updates):
    if not updates or any(u.num_samples <= 0 for u in updates):
        raise ValueError('Cannot aggregate empty updates or nonpositive weights')
    if any(u.payload_type != 'model_state' or u.local_keys for u in updates):
        raise ValueError('Baseline aggregation requires shared model_state; gradients/deltas/private keys need another adapter')
    if any(u.modalities != updates[0].modalities for u in updates):
        raise ValueError('Inconsistent modality metadata')
    ref = updates[0].state
    for update in updates:
        if update.state.keys() != ref.keys():
            raise ValueError('Inconsistent parameter keys')
        for k, value in update.state.items():
            if value.shape != ref[k].shape or value.dtype != ref[k].dtype:
                raise ValueError('Inconsistent parameter shape/dtype')
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError('Baseline aggregator requires finite floating state')
