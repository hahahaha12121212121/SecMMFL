"""Exercise the documented entry points without downloading any assets."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from src.benchmark_entry import ROOT, inspect, read_json

CONFIGS = ROOT / 'configs' / 'benchmark'


class PublicExamples(unittest.TestCase):
    def test_examples(self):
        examples = sorted(CONFIGS.glob('*.json'))
        self.assertEqual(len(examples), 4)
        for path in examples:
            with self.subTest(config=path.name):
                report = inspect(read_json(path))
                self.assertTrue(report['config_valid'])
                self.assertFalse(report['training_started'])
                self.assertEqual(report['run_count'], 3 if path.name.startswith('privacy') else 6)

    def test_resource_bounds(self):
        config = read_json(CONFIGS / 'byzantine_trimmed_mean.json')
        config['seeds'] = [0, 1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'three seeds'):
            inspect(config)

    def test_catalog_without_site_packages(self):
        result = subprocess.run([sys.executable, '-S', 'main.py', '--list-benchmark'],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        methods = json.loads(result.stdout)['methods']
        self.assertEqual({m['name'] for m in methods}, {
            'none', 'sign_flip', 'feature_patch', 'negative_loss', 'trimmed_mean',
            'gradient_clip', 'gradient_noise', 'update_clip'})

    def test_read_only_cli_from_repository_root(self):
        result = subprocess.run([sys.executable, '-S', str(ROOT / 'main.py'), '--validate-only',
                                 '--config', 'configs/benchmark/byzantine_trimmed_mean.json'],
                                cwd=ROOT.parents[1], capture_output=True, check=True, text=True)
        self.assertEqual(json.loads(result.stdout)['run_count'], 6)
