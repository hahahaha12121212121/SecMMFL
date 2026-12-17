"""Fairness must include actual engine scheduling, not only config names."""
import copy
import hashlib
import json
import unittest
from src.federated import run_federated, FederatedPhase, capture_engine_runs
from src.federation_contract import compare_engine_protocols, validate_engine_bundle, validate_engine_budget


def run_bundle(schedule=None, phases=None, kind='round'):
    report = run_federated(rounds=2, client_count=3,
        select_clients=lambda rid: (schedule or [[0, 2], [1, 2]])[rid - 1],
        local_update=lambda client, phase: client.client_id,
        aggregate=lambda phase, updates: sum(updates), phases=phases, schedule_kind=kind)
    return {'status': 'complete', 'federated_engine': {'engine': 'secfl.federated.v1', 'reports': [report]}}


class FederationContractTests(unittest.TestCase):
    def test_capture_records_actual_calls_as_immutable_copies(self):
        with capture_engine_runs() as executed:
            bundle = run_bundle()
        self.assertEqual(executed, bundle['federated_engine']['reports'])
        bundle['federated_engine']['reports'][0]['status'] = 'forged'
        self.assertEqual(executed[0]['status'], 'complete')
        with capture_engine_runs() as fresh:
            self.assertEqual(fresh, [])

    def test_actual_schedule_and_granularity_must_match(self):
        first = run_bundle()
        self.assertTrue(compare_engine_protocols(first, copy.deepcopy(first))['same_schedule'])
        with self.assertRaisesRegex(ValueError, 'schedules'):
            compare_engine_protocols(first, run_bundle([[2, 0], [1, 2]]))
        with self.assertRaisesRegex(ValueError, 'granularity'):
            compare_engine_protocols(first, run_bundle(kind='synchronous_minibatch'))
        with self.assertRaisesRegex(ValueError, 'schedules'):
            compare_engine_protocols(first, run_bundle(phases=lambda context: [
                FederatedPhase(context.client_ids), FederatedPhase(context.client_ids)]))

    def test_missing_failed_and_tampered_evidence_rejected(self):
        with self.assertRaisesRegex(ValueError, 'shared federated'):
            validate_engine_bundle({})
        for field, value in [('status', 'failed'), ('plan_sha256', 'wrong'), ('update_count', 99)]:
            changed = run_bundle()
            changed['federated_engine']['reports'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_engine_bundle(changed)

    def test_self_consistent_illegal_plans_and_wrong_budget_rejected(self):
        for mutation in ('client_range', 'duplicate', 'phase_id', 'subset', 'missing'):
            bundle = run_bundle()
            report = bundle['federated_engine']['reports'][0]
            if mutation == 'client_range':
                report['client_count'] = 1
            elif mutation == 'duplicate':
                report['phases'][0]['client_ids'] = [0, 0]
            elif mutation == 'phase_id':
                report['phases'][0]['round_id'] = 999
            elif mutation == 'subset':
                report['phases'][0]['client_ids'] = [1, 2]
            else:
                del report['phases'][0]['phase_id']
            plan = {k: report[k] for k in ('round_clients', 'phases')}
            report['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True,
                separators=(',', ':')).encode()).hexdigest()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_engine_bundle(bundle)
        with self.assertRaisesRegex(ValueError, 'budget'):
            validate_engine_budget(run_bundle(), {'rounds': 3, 'clients': 3, 'clients_per_round': 2})
        with self.assertRaisesRegex(ValueError, 'number'):
            validate_engine_budget(run_bundle(), {'rounds': 2, 'clients': 3, 'clients_per_round': 2}, 2)
        failed = run_bundle()
        failed['status'] = 'failed'
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            compare_engine_protocols(run_bundle(), failed)


if __name__ == '__main__':
    unittest.main()
