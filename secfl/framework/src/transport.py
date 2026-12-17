from metrics import payload_bytes


class TransportLedger:
    """In-process simulation ledger; accounts every submitted tensor message once."""
    def __init__(self):
        self.events = []

    def send(self, payload, direction, kind, round_id, client_id):
        if direction not in ('upload', 'download'):
            raise ValueError('Unknown transport direction')
        size = payload_bytes(payload)
        self.events.append({'round': round_id, 'client_id': client_id,
                            'direction': direction, 'kind': kind, 'logical_bytes': size,
                            'serialized_bytes': None, 'wire_bytes': None})
        return size
