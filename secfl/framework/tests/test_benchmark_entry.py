"""Unified dispatch, paired fairness, seed reporting and execution boundaries."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.benchmark_entry import ROOT, compile_config, read_json, run
from benchmarks.runner import statistics_for


def example(name='byzantine_sign_flip'):
    return read_json(ROOT / 'configs/benchmark' / (name + '.json'))


class UnifiedConfigTests(unittest.TestCase):

    def test_invalid_category_method_protocol_or_seed_rejected(self):
        for field, value in [('task_type', 'privacy_attack'), ('task', 'unknown'),
                             ('method', {'name': 'unknown'}), ('seeds', [42, 42]),
                             ('seeds', [True]), ('seeds', []), ('typo', 1)]:
            c = example()
            c[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                compile_config(c)

    def test_attack_capability_is_explicit_and_not_selected_twice(self):
        c = example()
        del c['method']['params']['malicious_fraction']
        with self.assertRaisesRegex(ValueError, 'declare malicious_fraction'):
            compile_config(c)
        c = example()
        c['security']['attack'] = {'name': 'none'}
        with self.assertRaisesRegex(ValueError, 'selected twice'):
            compile_config(c)

    def test_attack_pairs_share_training_defenses_and_seed(self):
        for plan in compile_config(example())['plans']:
            a, b = plan['baseline'], plan['candidate']
            self.assertEqual(a['seed'], b['seed'])
            self.assertEqual(a['dataset'], b['dataset'])
            self.assertEqual(a['defenses'], b['defenses'])
            self.assertEqual(a['privacy_probes'], b['privacy_probes'])
            self.assertEqual(a['attack']['name'], 'none')
            self.assertEqual(b['attack']['name'], 'sign_flip')

    def test_defense_pair_preserves_attack_and_changes_only_defense(self):
        for plan in compile_config(example('byzantine_trimmed_mean'))['plans']:
            a, b = plan['baseline'], plan['candidate']
            self.assertEqual(a['attack'], b['attack'])
            self.assertEqual(a['defenses'], [])
            self.assertEqual(b['defenses'], [{'name': 'trimmed_mean', 'trim_ratio': 0.2}])

    def test_no_comparison_without_baseline(self):
        c = example()
        del c['baseline']
        with self.assertRaisesRegex(ValueError, 'together'):
            compile_config(c)


class UnifiedExecutionTests(unittest.TestCase):
    def test_seed_statistics_preserve_missing_and_single_seed_uncertainty(self):
        self.assertEqual(statistics_for([1, 3, None]), dict(n=2, missing=1, mean=2, std=2**0.5))
        self.assertIsNone(statistics_for([1])['std'])
        self.assertIsNone(statistics_for([None])['mean'])

    def test_paired_smoke_outputs_protocol_evidence_and_seed_statistics(self):
        c = example(); c['seeds'] = [42, 43]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = run(c, directory, smoke=True)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['mode'], 'synthetic_verification')
            self.assertEqual(len(result['runs']), 2)
            for record in result['runs']:
                a, b = (record[role]['raw_summary'] for role in ('baseline', 'candidate'))
                self.assertEqual(a['protocol_hash'], b['protocol_hash'])
                self.assertEqual(a['split_hash'], b['split_hash'])
                self.assertEqual(a['initial_model_hash'], b['initial_model_hash'])
            statistics = result['aggregate']['candidate']['accuracy']
            self.assertEqual(statistics['n'], 2)
            self.assertIsNotNone(statistics['std'])
            self.assertIn('negative_loss.mia_auc', result['aggregate']['candidate'])
            self.assertTrue((Path(result['run_path']) / 'metrics.csv').is_file())

    def test_defense_smoke_does_not_change_attack_budget(self):
        c = example('byzantine_trimmed_mean'); c['seeds'] = [42]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = run(c, directory, smoke=True)
        self.assertEqual(result['runs'][0]['comparison']['kind'], 'defense')
        self.assertIsNone(result['aggregate']['candidate']['accuracy']['std'])

    def test_failed_candidate_keeps_failure_and_baseline_artifacts(self):
        c = example(); c['seeds'] = [42]
        from src.runtime import run as execute
        calls = 0
        def fail_second(config, output):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError('injected candidate failure')
            return execute(config, output)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            with patch('src.runtime.run', side_effect=fail_second), self.assertRaisesRegex(RuntimeError, 'injected'):
                run(c, directory, smoke=True)
            destination = next(Path(directory).iterdir())
            self.assertEqual(read_json(destination / 'summary.json')['status'], 'failed')
            self.assertTrue((destination / 'failure.txt').is_file())
            self.assertTrue(list((destination / 'seed_42/baseline').glob('*/summary.json')))


if __name__ == '__main__':
    unittest.main()
