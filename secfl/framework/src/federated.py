"""Shared sequential round/phase/client scheduling, independent of ML libraries.

Callbacks own models, local minibatches, messages and evaluation. This engine
owns their ordering and records only scheduling metadata, never a phase's
opaque payload, model tensors, attack identities or evaluator truth.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path


ENGINE = 'secfl.federated.v1'
_ACTIVE_RUNS = ContextVar('secfl_federated_runs', default=None)


@contextmanager
def capture_engine_runs():
    """Admission records actual engine calls, independent of adapter claims."""
    reports = []
    token = _ACTIVE_RUNS.set(reports)
    try:
        yield reports
    finally:
        _ACTIVE_RUNS.reset(token)


@dataclass(frozen=True)
class RoundContext:
    round_id: int
    client_ids: tuple


@dataclass(frozen=True)
class FederatedPhase:
    client_ids: tuple
    payload: object = None


@dataclass(frozen=True)
class PhaseContext:
    round_id: int
    phase_id: int
    client_ids: tuple
    payload: object = None


@dataclass(frozen=True)
class ClientContext:
    round_id: int
    phase_id: int
    client_id: int


def _ids(values, client_count, allowed=None):
    if not isinstance(values, (list, tuple, range)):
        raise ValueError('Client selection must be a list, tuple or range of integers')
    ids = tuple(values)
    if not ids or any(type(cid) is not int or not 0 <= cid < client_count for cid in ids):
        raise ValueError('Client IDs must be nonempty integers within client_count')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate client IDs in schedule')
    if allowed is not None and not set(ids) <= set(allowed):
        raise ValueError('Phase clients must be a subset of this round selection')
    return ids


def run_federated(*, rounds, client_count, select_clients, local_update, aggregate,
                  begin_round=None, end_round=None, phases=None, broadcast=None,
                  after_aggregate=None, apply_aggregate=None, report_path=None, schedule_kind='round'):
    """Run the shared schedule without constructing models or consuming RNG.

    ``select_clients(round_id)`` is called once per round while freezing the
    round plan, before training callbacks. Optional ``phases(round_context)``
    yields ``FederatedPhase`` objects, enabling synchronous minibatch exchange.
    Phase generation may advance data iterators but must not train clients.
    ``local_update(client_context, phase_context)`` returns an opaque message;
    ``aggregate(phase_context, messages)`` receives messages in client order.
    ``apply_aggregate(client_context, phase_context, merged)`` applies a shared
    server result to each active client's private state, in phase client order.
    ``report_path`` accepts a JSON file or a directory for engine_protocol.json.
    """
    # Invalid configuration must still produce a JSON failure receipt without
    # allowing an unserializable argument to mask the validation exception.
    report = dict(engine=ENGINE, status='running',
                  schedule_kind=schedule_kind if isinstance(schedule_kind, str) else None,
                  planned_round_count=rounds if type(rounds) is int else None,
                  client_count=client_count if type(client_count) is int else None,
                  round_clients=[], phases=[], round_count=0, phase_count=0,
                  update_count=0, apply_count=0, plan_sha256=None, last_stage='validation')
    destination = None
    if report_path is not None:
        destination = Path(report_path)
        if destination.suffix.lower() != '.json':
            destination = destination / 'engine_protocol.json'

    def save():
        plan = dict(round_clients=report['round_clients'], phases=report['phases'])
        report['plan_sha256'] = hashlib.sha256(json.dumps(
            plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.tmp')
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            temporary.replace(destination)

    try:
        if type(rounds) is not int or rounds < 1 or type(client_count) is not int or client_count < 1:
            raise ValueError('rounds and client_count must be positive integers')
        if not isinstance(schedule_kind, str) or not schedule_kind.strip():
            raise ValueError('schedule_kind must be a nonempty string')
        for name, callback in (('select_clients', select_clients), ('local_update', local_update), ('aggregate', aggregate)):
            if not callable(callback):
                raise ValueError(name + ' must be callable')
        for name, callback in (('begin_round', begin_round), ('end_round', end_round),
                               ('phases', phases), ('broadcast', broadcast), ('after_aggregate', after_aggregate),
                               ('apply_aggregate', apply_aggregate)):
            if callback is not None and not callable(callback):
                raise ValueError(name + ' must be callable when provided')
        report['last_stage'] = 'select_clients'
        for rid in range(1, rounds + 1):
            report['round_clients'].append(list(_ids(select_clients(rid), client_count)))
        save()
        for rid, selected in enumerate(report['round_clients'], 1):
            round_context = RoundContext(rid, tuple(selected))
            report['active_round'] = rid
            report['last_stage'] = 'begin_round'
            if begin_round is not None:
                begin_round(round_context)
            phase_source = phases(round_context) if phases is not None else (FederatedPhase(round_context.client_ids),)
            phase_count = 0
            for phase_id, phase in enumerate(phase_source, 1):
                report['last_stage'] = 'phase_validation'
                if not isinstance(phase, FederatedPhase):
                    raise ValueError('phases must yield FederatedPhase objects')
                ids = _ids(phase.client_ids, client_count, round_context.client_ids)
                phase_context = PhaseContext(rid, phase_id, ids, phase.payload)
                report['active_phase'] = phase_id
                report['phases'].append(dict(round_id=rid, phase_id=phase_id, client_ids=list(ids)))
                messages = []
                for cid in ids:
                    client_context = ClientContext(rid, phase_id, cid)
                    report['active_client'] = cid
                    if broadcast is not None:
                        report['last_stage'] = 'broadcast'
                        broadcast(client_context, phase_context)
                    report['last_stage'] = 'local_update'
                    messages.append(local_update(client_context, phase_context))
                    report['update_count'] += 1
                report.pop('active_client', None)
                report['last_stage'] = 'aggregate'
                merged = aggregate(phase_context, messages)
                report['last_stage'] = 'after_aggregate'
                if after_aggregate is not None:
                    after_aggregate(phase_context, merged)
                if apply_aggregate is not None:
                    for cid in ids:
                        report['active_client'] = cid
                        report['last_stage'] = 'apply_aggregate'
                        apply_aggregate(ClientContext(rid, phase_id, cid), phase_context, merged)
                        report['apply_count'] += 1
                    report.pop('active_client', None)
                report['phase_count'] += 1
                phase_count += 1
            if not phase_count:
                raise ValueError('Every federated round must contain a nonempty phase')
            report['last_stage'] = 'end_round'
            if end_round is not None:
                end_round(round_context)
            report['round_count'] += 1
            report.pop('active_phase', None)
            save()
        report.pop('active_round', None)
        report['last_stage'] = 'complete'
        report['status'] = 'complete'
        save()
        collector = _ACTIVE_RUNS.get()
        if collector is not None:
            collector.append(json.loads(json.dumps(report)))
        return report
    except BaseException as exc:
        report['status'] = 'failed'
        report['error'] = dict(type=type(exc).__name__, message=str(exc))
        save()
        raise
