"""Server operations share no attacker identity or test labels."""
import time

def snapshot_state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}

def aggregate_into(model, aggregator, updates, security=None, round_id=0):
    """Apply the selected aggregator, including aggregation-stage defenses."""
    start = time.perf_counter()
    merged = (security.aggregate(updates, snapshot_state(model), round_id) if security
              else aggregator.aggregate(updates))
    model.load_state_dict(merged)
    return time.perf_counter() - start
