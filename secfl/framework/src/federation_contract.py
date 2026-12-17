"""Standard-library checks for completed shared-engine scheduling evidence."""
import hashlib
import json
from src.federated import ENGINE


def _client_ids(values, client_count, allowed=None):
    if (not isinstance(values, list) or not values or
            any(type(cid) is not int or not 0 <= cid < client_count for cid in values) or
            len(set(values)) != len(values) or (allowed is not None and not set(values) <= set(allowed))):
        raise ValueError('Invalid client IDs in federated engine plan')


def validate_engine_bundle(result):
    bundle = result.get('federated_engine')
    if not isinstance(bundle, dict) or bundle.get('engine') != ENGINE:
        raise ValueError('Benchmark execution requires the shared federated engine')
    reports = bundle.get('reports')
    if not isinstance(reports, list) or not reports:
        raise ValueError('Shared federated engine reports are missing')
    plans = []
    for report in reports:
        if (not isinstance(report, dict) or report.get('engine') != ENGINE or
                report.get('status') != 'complete'):
            raise ValueError('Incomplete or incompatible federated engine report')
        rounds, phases = report.get('round_clients'), report.get('phases')
        client_count = report.get('client_count')
        if type(client_count) is not int or client_count < 1:
            raise ValueError('Invalid federated engine client_count')
        if (not isinstance(rounds, list) or not rounds or not isinstance(phases, list) or not phases or
                any(type(report.get(key)) is not int for key in (
                    'round_count', 'planned_round_count', 'phase_count', 'update_count', 'apply_count')) or
                report.get('round_count') != len(rounds) or report.get('planned_round_count') != len(rounds) or
                report.get('phase_count') != len(phases)):
            raise ValueError('Inconsistent federated engine schedule counts')
        for ids in rounds:
            _client_ids(ids, client_count)
        phase_counts, previous_round, updates = [0] * len(rounds), 0, 0
        for phase in phases:
            if not isinstance(phase, dict) or set(phase) != {'round_id', 'phase_id', 'client_ids'}:
                raise ValueError('Malformed federated engine phase')
            rid, pid = phase['round_id'], phase['phase_id']
            if (type(rid) is not int or type(pid) is not int or not 1 <= rid <= len(rounds) or
                    rid < previous_round or rid > previous_round + 1 or pid != phase_counts[rid - 1] + 1):
                raise ValueError('Federated engine round/phase IDs must be consecutive')
            _client_ids(phase['client_ids'], client_count, rounds[rid - 1])
            updates += len(phase['client_ids'])
            phase_counts[rid - 1] += 1
            previous_round = rid
        if (not all(phase_counts) or report['update_count'] != updates or
                report['apply_count'] not in (0, updates)):
            raise ValueError('Inconsistent federated engine phase/update counts')
        if not isinstance(report.get('schedule_kind'), str) or not report['schedule_kind'].strip():
            raise ValueError('Missing federated engine schedule_kind')
        plan = dict(round_clients=rounds, phases=phases)
        digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':'),
                                          allow_nan=False).encode('utf-8')).hexdigest()
        if digest != report.get('plan_sha256'):
            raise ValueError('Federated engine plan hash changed')
        plans.append(dict(engine=ENGINE, schedule_kind=report['schedule_kind'],
                          client_count=report['client_count'], plan_sha256=digest,
                          round_count=len(rounds), phase_count=len(phases),
                          update_count=report['update_count'], apply_count=report['apply_count']))
    return plans


def validate_engine_budget(result, training, expected_runs=1):
    plans = validate_engine_bundle(result)
    if type(expected_runs) is not int or expected_runs < 1 or len(plans) != expected_runs:
        raise ValueError('Unexpected number of federated engine executions')
    for report in result['federated_engine']['reports']:
        if (report['round_count'] != training['rounds'] or report['client_count'] != training['clients'] or
                any(len(ids) != training['clients_per_round'] for ids in report['round_clients'])):
            raise ValueError('Federated engine schedule differs from configured training budget')
    return plans


def compare_engine_protocols(baseline, candidate):
    if baseline.get('status') != 'complete' or candidate.get('status') != 'complete':
        raise ValueError('Incomplete/failed results cannot be compared')
    first, second = validate_engine_bundle(baseline), validate_engine_bundle(candidate)
    if first != second:
        raise ValueError('Different shared federated engine schedules or update granularity')
    return {'engine': ENGINE, 'plans': first, 'same_schedule': True}
