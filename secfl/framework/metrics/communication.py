import torch

def payload_bytes(value):
    """Logical tensor payload only; NOT serialized/network wire size."""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(payload_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(payload_bytes(v) for v in value)
    raise TypeError('Transport accounting needs tensors or containers of tensors')
