"""Schedule contracts and feature mathematical equivalence to the old loop."""
import copy
from dataclasses import FrozenInstanceError
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
import io

from src.federated import ENGINE, FederatedPhase, run_federated

ROOT = Path(__file__).resolve().parents[1]


class FederatedEngineTests(unittest.TestCase):
    def test_default_order_callbacks_once_and_reference_preservation(self):
        events, returned = [], []
        message = object()

        def select(rid):
            events.append(('select', rid))
            return [2, 0]

        def begin(ctx):
            events.append(('begin', ctx.round_id))
            self.assertEqual(ctx.client_ids, (2, 0))
            with self.assertRaises(FrozenInstanceError):
                ctx.round_id = 7

        def local(client, phase):
            events.append(('local', client.round_id, client.client_id))
            self.assertEqual(client.phase_id, 1)
            return message

        def aggregate(phase, messages):
            events.append(('aggregate', phase.round_id))
            self.assertTrue(all(value is message for value in messages))
            result = object()
            returned.append(result)
            return result

        report = run_federated(rounds=2, client_count=3, select_clients=select,
            begin_round=begin, local_update=local, aggregate=aggregate,
            broadcast=lambda client, phase: events.append(('broadcast', client.round_id, client.client_id)),
            after_aggregate=lambda phase, result: events.append(('after', phase.round_id)),
            apply_aggregate=lambda client, phase, result: (self.assertIs(result, returned[-1]),
                events.append(('apply', client.round_id, client.client_id))),
            end_round=lambda ctx: events.append(('end', ctx.round_id)))
        expected = [('select', 1), ('select', 2)]
        for rid in (1, 2):
            expected.extend([('begin', rid), ('broadcast', rid, 2), ('local', rid, 2),
                             ('broadcast', rid, 0), ('local', rid, 0), ('aggregate', rid),
                             ('after', rid), ('apply', rid, 2), ('apply', rid, 0), ('end', rid)])
        self.assertEqual(events, expected)
        self.assertEqual((report['round_count'], report['phase_count'], report['update_count'], report['apply_count']), (2, 2, 4, 4))
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['engine'], ENGINE)

    def test_synchronous_phases_preserve_active_order_and_hide_payload(self):
        payload, observed = object(), []
        def phases(ctx):
            yield FederatedPhase((1, 0), payload)
            yield FederatedPhase((0,), payload)
        def local(client, phase):
            self.assertIs(phase.payload, payload)
            observed.append((client.round_id, client.phase_id, client.client_id))
            return client.client_id
        with tempfile.TemporaryDirectory() as tmp:
            report = run_federated(rounds=1, client_count=2, select_clients=lambda rid: [0, 1],
                phases=phases, local_update=local, aggregate=lambda phase, messages: sum(messages),
                report_path=tmp, schedule_kind='synchronous_gradient')
            saved = json.loads((Path(tmp) / 'engine_protocol.json').read_text())
        self.assertEqual(observed, [(1, 1, 1), (1, 1, 0), (1, 2, 0)])
        self.assertEqual(saved, report)
        self.assertEqual(report['phase_count'], 2)
        self.assertNotIn('payload', json.dumps(saved))

    def test_invalid_plans_fail_before_client_updates(self):
        cases = [dict(select=[0, 0]), dict(select=[]), dict(select=[True]), dict(select=[2]),
                 dict(select=[0], phases=[FederatedPhase((1,))]),
                 dict(select=[0, 1], phases=[FederatedPhase((0, 0))]),
                 dict(select=[0], phases=[FederatedPhase(())]), dict(select=[0], phases=[]),
                 dict(select=[0], phases=[object()])]
        for case in cases:
            updates = []
            with self.subTest(case=case), self.assertRaises(ValueError):
                run_federated(rounds=1, client_count=2, select_clients=lambda rid: case['select'],
                    phases=(lambda ctx: iter(case['phases'])) if 'phases' in case else None,
                    local_update=lambda client, phase: updates.append(client), aggregate=lambda phase, messages: None)
            self.assertEqual(updates, [])

    def test_counts_and_callback_types_are_strict(self):
        defaults = dict(rounds=1, client_count=1, select_clients=lambda rid: [0],
                        local_update=lambda client, phase: None, aggregate=lambda phase, messages: None)
        for changes in (dict(rounds=True), dict(rounds=0), dict(client_count=False),
                        dict(client_count=1.0), dict(select_clients=None), dict(end_round=3),
                        dict(apply_aggregate=False), dict(schedule_kind='')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                run_federated(**dict(defaults, **changes))

    def test_failed_receipt_keeps_stage_and_partial_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'schedule.json'
            def local(client, phase):
                if client.client_id == 1:
                    raise RuntimeError('fixture failure')
                return object()
            with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                run_federated(rounds=2, client_count=2, select_clients=lambda rid: [0, 1],
                    local_update=local, aggregate=lambda phase, messages: None, report_path=path)
            saved = json.loads(path.read_text())
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(saved['last_stage'], 'local_update')
        self.assertEqual(saved['active_client'], 1)
        self.assertEqual((saved['update_count'], saved['phase_count'], saved['round_count']), (1, 0, 0))
        self.assertEqual(saved['round_clients'], [[0, 1], [0, 1]])
        self.assertEqual(len(saved['plan_sha256']), 64)

    def test_no_rng_consumption_and_plan_hash_is_payload_independent(self):
        before = random.getstate()
        def run(payload):
            return run_federated(rounds=2, client_count=2, select_clients=lambda rid: [1, 0],
                phases=lambda ctx: [FederatedPhase(ctx.client_ids, payload)],
                local_update=lambda client, phase: None, aggregate=lambda phase, messages: None)
        a, b = run(object()), run({'membership_truth': [1, 0]})
        self.assertEqual(before, random.getstate())
        self.assertEqual(a['plan_sha256'], b['plan_sha256'])
        self.assertNotIn('membership', json.dumps(b))

    def test_import_uses_standard_library_only(self):
        code = "import sys; from src.federated import run_federated; assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules"
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch not installed in this test interpreter')
class FeatureEngineEquivalenceTests(unittest.TestCase):
    def legacy_parameters(self, config):
        """Reference pre-migration round/client schedule using the same kernels."""
        import numpy as np
        import torch
        from src.runtime import prepare
        from src.models import TwoTower
        from src.security import SecurityPipeline
        from src.client import train_local
        from src.server import snapshot_state, aggregate_into
        from evaluators import predict
        from metrics import classification
        torch.set_num_threads(config['threads'])
        np.random.seed(config['seed'])
        torch.manual_seed(config['seed'])
        torch.use_deterministic_algorithms(True)
        bundle, clients, schedule, manifest = prepare(config)
        x, _ = bundle.splits['train']
        args = dict(image_dim=x['image'].shape[1], text_dim=x['text'].shape[1], hidden=config['hidden'], classes=bundle.classes)
        server, worker = TwoTower(**args), TwoTower(**args)
        initial = hashlib.sha256(b''.join(value.detach().numpy().tobytes() for value in server.state_dict().values())).hexdigest()
        nmal = int(config['clients'] * config['attack']['malicious_fraction'])
        malicious = np.random.RandomState(config['seed'] + 2).choice(config['clients'], nmal, replace=False).tolist()
        security = SecurityPipeline(config)
        steps = 0
        for rid, selected in enumerate(schedule, 1):
            global_state, updates = snapshot_state(server), []
            for cid in selected:
                update, cost = train_local(worker, global_state, bundle.splits['train'], clients[cid], config,
                    security.attack, cid in malicious, rid, cid, security)
                updates.append(update)
                steps += cost['optimizer_steps']
            aggregate_into(server, security.aggregator, updates, security, rid)
            predict(server, bundle.splits['val'])
        test = classification(predict(server, bundle.splits['test']), bundle.splits['test'][1])
        return snapshot_state(server), initial, schedule, steps, test

    def test_clean_attack_and_defense_match_legacy_model_parameters_exactly(self):
        import torch
        from src.runtime import run
        for case in ('clean', 'sign_flip_trimmed', 'feature_patch'):
            config = json.loads((ROOT / 'configs/smoke_clean.json').read_text())
            config.update(seed=19, rounds=2, clients=3, clients_per_round=3, hidden=4,
                          batch_size=4, local_epochs=1, save_checkpoint=True, evaluate_mia=False)
            config['dataset'].update(train_size=18, val_size=7, test_size=11)
            if case == 'sign_flip_trimmed':
                config['attack'] = dict(name='sign_flip', malicious_fraction=1 / 3, scale=2.0)
                config['defenses'] = [dict(name='trimmed_mean', trim_ratio=.34)]
            elif case == 'feature_patch':
                config['attack'] = dict(name='feature_patch', malicious_fraction=1 / 3,
                                       poison_rate=.5, width=1, value=2.0, target=1, modality='image')
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                expected, initial, schedule, steps, metrics = self.legacy_parameters(copy.deepcopy(config))
                result = run(config, Path(tmp))
                checkpoint = torch.load(Path(result['run_path']) / 'final.pt', map_location='cpu', weights_only=True)
                self.assertEqual(result['initial_model_hash'], initial)
                self.assertEqual(result['optimizer_steps'], steps)
                self.assertEqual(result['federated_engine']['engine'], ENGINE)
                report = result['federated_engine']['reports'][0]
                self.assertEqual(report['round_clients'], schedule)
                self.assertEqual(report['update_count'], 6)
                self.assertEqual(report['phase_count'], 2)
                for key in expected:
                    self.assertTrue(torch.equal(expected[key], checkpoint['model_state'][key]), (case, key))
                for key, value in metrics.items():
                    self.assertEqual(result['final'][key], value, (case, key))


if __name__ == '__main__':
    unittest.main()
