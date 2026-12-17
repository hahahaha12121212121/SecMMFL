"""Feature-training extension contracts; hooks never receive evaluator truth."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class HookContext:
    round_id: int
    client_id: Optional[int] = None
    local_step: int = 0
    payload_type: str = 'model_state'
    modalities: tuple = ('image', 'text')


class AttackPlugin:
    """Local attacks may inspect their own batch and the received global model."""
    stages = ()

    def poison_batch(self, batch, labels, generator):
        return batch, labels, 0

    def transform_loss(self, loss, model, batch, labels, context):
        return loss

    def process_gradients(self, model, context, generator):
        pass

    def transform_update(self, local, global_state):
        return local

    def transform_message(self, update, global_state, context):
        update.state = self.transform_update(update.state, global_state)
        return update


class DefensePlugin:
    """Ordered local/upload/server hooks, without malicious IDs or test labels."""
    stages = ()

    def transform_loss(self, loss, model, batch, labels, context):
        return loss

    def process_gradients(self, model, context, generator):
        pass

    def transform_message(self, update, global_state, context):
        return update

    def filter_updates(self, updates, global_state, context):
        return updates
