"""Behavioral regressions for composition, observations and held-out evaluation."""
import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
import torch
from algorithms.base import ClientUpdate, validate_updates
from benchmarks.compare import compare
from src.client import train_local
from src.lifecycle import AttackPlugin, DefensePlugin, HookContext
from src.registry import ATTACKS, DEFENSES
from src.security import SecurityPipeline
from src.runtime import run

ROOT = Path(__file__).resolve().parents[1]


def config():
    value = json.loads((ROOT / 'configs/smoke_clean.json').read_text())
    value.update(rounds=2, clients=2, clients_per_round=2, hidden=4,
                 batch_size=4, save_checkpoint=False, evaluate_mia=False)
    value['dataset'].update(train_size=12, val_size=7, test_size=11)
    return value


class SecurityTests(unittest.TestCase):
    def test_local_hooks_execute_in_order_and_keep_attacker_truth_out_of_context(self):
        calls = []
        class Attack(AttackPlugin):
            stages = ('loss', 'gradient', 'upload')
            def transform_loss(self, loss, model, batch, labels, context):
                calls.append('attack_loss')
                self.assert_context(context)
                return loss
            @staticmethod
            def assert_context(context):
                assert not hasattr(context, 'malicious') and not hasattr(context, 'test_labels')
            def process_gradients(self, model, context, generator):
                calls.append('attack_gradient')
                for p in model.parameters():
                    p.grad.zero_()
            def transform_update(self, local, global_state):
                calls.append('attack_upload')
                return local
        class Defense(DefensePlugin):
            stages = ('loss', 'gradient', 'upload')
            def transform_loss(self, loss, model, batch, labels, context):
                calls.append('defense_loss')
                return loss
            def process_gradients(self, model, context, generator):
                calls.append('defense_gradient')
            def transform_message(self, update, global_state, context):
                calls.append('defense_upload')
                return update
        with patch.dict(ATTACKS.items, {'test_hooks': Attack}), patch.dict(DEFENSES.items, {'test_hooks': Defense}):
            c = config()
            c['attack'] = {'name': 'test_hooks', 'malicious_fraction': 1.0}
            c['defenses'] = [{'name': 'test_hooks'}]
            c['batch_size'] = 2
            model = torch.nn.Linear(2, 2)
            class Wrapper(torch.nn.Module):
                def __init__(self, inner):
                    super().__init__(); self.inner = inner
                def forward(self, batch):
                    return self.inner(batch['image'])
            worker = Wrapper(model)
            initial = {k: v.detach().clone() for k, v in worker.state_dict().items()}
            security = SecurityPipeline(c)
            split = ({'image': torch.randn(2, 2), 'text': torch.randn(2, 2)}, torch.tensor([0, 1]))
            update, _ = train_local(worker, initial, split, [0, 1], c, security.attack, True, 1, 0, security)
            self.assertEqual(calls, ['attack_loss', 'defense_loss', 'attack_gradient', 'defense_gradient',
                                     'attack_upload', 'defense_upload'])
            self.assertTrue(all(torch.equal(initial[k], update.state[k]) for k in initial))

    def test_server_clip_limits_poisoned_delta_without_attacker_ids(self):
        security = SecurityPipeline({'defenses': [{'name': 'update_clip', 'max_norm': 2.0}]})
        global_state = {'w': torch.tensor([10., 10.])}
        updates = [ClientUpdate(0, 1, {'w': torch.tensor([110., 10.])})]
        self.assertTrue(torch.allclose(security.aggregate(updates, global_state, 1)['w'], torch.tensor([12., 10.])))
        self.assertEqual(updates[0].state['w'][0], 110)

    def test_aggregation_defense_runs_once(self):
        security = SecurityPipeline({'defenses': [{'name': 'trimmed_mean', 'trim_ratio': .2}]})
        self.assertIs(security.aggregator, security.defenses[0][1])
        security.aggregator.aggregate = Mock(wraps=security.aggregator.aggregate)
        updates = [ClientUpdate(i, 1, {'w': torch.tensor([float(x)])}) for i, x in enumerate([-100, 2, 3, 4, 100])]
        self.assertEqual(security.aggregate(updates, {'w': torch.tensor([0.])}, 1)['w'].item(), 3.)
        security.aggregator.aggregate.assert_called_once()

    def test_noise_is_repeatable_and_does_not_consume_training_rng(self):
        model = torch.nn.Linear(2, 1)
        defense = SecurityPipeline({'defenses': [{'name': 'gradient_noise', 'std': .3}]}).local_defenses[0]
        outputs = []
        initial_rng = torch.get_rng_state().clone()
        for _ in range(2):
            for p in model.parameters():
                p.grad = torch.zeros_like(p)
            defense.process_gradients(model, HookContext(1, 0), torch.Generator().manual_seed(7))
            outputs.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        self.assertTrue(torch.equal(initial_rng, torch.get_rng_state()))

    def test_rejects_ignored_settings_duplicate_aggregation_and_private_payloads(self):
        for value in ({'defenses': [{'name': 'gradient_clip', 'max_nrom': 1}]},
                      {'defenses': [{'name': 'gradient_noise'}, {'name': 'gradient_noise'}]},
                      {'aggregator': {'name': 'trimmed_mean'}, 'defenses': [{'name': 'trimmed_mean'}]}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SecurityPipeline(value)
        for value in (ClientUpdate(0, 1, {'w': torch.zeros(1)}, payload_type='gradient'),
                      ClientUpdate(0, 1, {'w': torch.zeros(1)}, local_keys=('w',))):
            with self.assertRaisesRegex(ValueError, 'model_state'):
                validate_updates([value])

    def test_validation_is_per_round_test_is_only_after_training(self):
        from evaluators import predict
        sizes = []
        def record(model, split):
            sizes.append(len(split[1]))
            return predict(model, split)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch('src.runtime.predict', side_effect=record):
            result = run(config(), tmp)
            self.assertEqual(sizes, [7, 7, 11])
            self.assertEqual(result['final']['split'], 'test')
            self.assertEqual(result['validation_final']['split'], 'val')
            with (Path(result['run_path']) / 'round_results.csv').open() as f:
                self.assertEqual({r['split'] for r in csv.DictReader(f)}, {'val'})

    def test_attack_defense_privacy_combination_retains_comparable_protocol(self):
        clean, attacked, protected = config(), config(), config()
        for c in (clean, attacked, protected):
            c['privacy_probes'] = [{'name': 'negative_loss'}]
        attacked['attack'] = {'name': 'sign_flip', 'scale': 5., 'malicious_fraction': .5}
        protected.update(attack=copy.deepcopy(attacked['attack']), defenses=[{'name': 'update_clip', 'max_norm': .1}])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            a, b, c = (run(value, tmp) for value in (clean, attacked, protected))
        self.assertEqual(a['protocol_hash'], c['protocol_hash'])
        self.assertIn('negative_loss', c['privacy']['probes'])
        self.assertEqual(compare(a, b, 'attack')['kind'], 'attack')
        self.assertEqual(compare(b, c, 'defense')['kind'], 'defense')
        with self.assertRaisesRegex(ValueError, 'same defense'):
            compare(a, c, 'attack')


if __name__ == '__main__':
    unittest.main()
